#include "CheckpointMetadata.h"
#include <algorithm>
#include <cstring>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string_view>

namespace ckn::weights_tool {
namespace {
// This reads a checkpoint's data-only metadata. GLOBAL and REDUCE tokens are
// represented as data; no module, constructor or checkpoint code is executed.
struct Node {
    enum class Kind { None, Integer, String, Global, Tuple, List, Dict, Mark, Storage, Tensor, Opaque } kind = Kind::None;
    int64_t integer = 0;
    std::string text, dtype;
    std::vector<std::shared_ptr<Node>> items;
    std::map<std::string, std::shared_ptr<Node>> dict;
    CheckpointTensor tensor;
};
using Value = std::shared_ptr<Node>;
Value make(Node::Kind kind) { auto value = std::make_shared<Node>(); value->kind = kind; return value; }
class Reader {
    std::span<const std::byte> bytes;
    size_t position = 0;
    std::vector<Value> stack;
    std::map<uint32_t, Value> memo;
    template<class T> T read() {
        if (position > bytes.size() || sizeof(T) > bytes.size() - position) fail("truncated opcode");
        T value; std::memcpy(&value, bytes.data() + position, sizeof(value)); position += sizeof(value); return value;
    }
    [[noreturn]] void fail(const char* reason) { throw std::runtime_error(std::string("Invalid checkpoint metadata: ") + reason); }
    std::string string(size_t count) {
        if (position > bytes.size() || count > bytes.size() - position) fail("truncated string");
        std::string value(reinterpret_cast<const char*>(bytes.data() + position), count); position += count; return value;
    }
    std::string line() {
        size_t begin = position;
        while (position < bytes.size() && bytes[position] != std::byte{'\n'}) ++position;
        if (position == bytes.size()) fail("unterminated line");
        std::string value(reinterpret_cast<const char*>(bytes.data() + begin), position - begin); ++position; return value;
    }
    Value pop() { if (stack.empty()) fail("empty value stack"); auto value = stack.back(); stack.pop_back(); return value; }
    Value top() { if (stack.empty()) fail("empty value stack"); return stack.back(); }
    std::vector<Value> marked() {
        auto mark = std::find_if(stack.rbegin(), stack.rend(), [](const auto& value) { return value->kind == Node::Kind::Mark; });
        if (mark == stack.rend()) fail("missing tuple mark");
        size_t index = stack.size() - size_t(mark - stack.rbegin()) - 1;
        std::vector<Value> values(stack.begin() + index + 1, stack.end()); stack.resize(index); return values;
    }
    void sequence(Node::Kind kind, size_t count) {
        if (count > stack.size()) fail("tuple underflow");
        auto value = make(kind); value->items.assign(stack.end() - count, stack.end()); stack.resize(stack.size() - count); stack.push_back(value);
    }
    void pairs(Value target, const std::vector<Value>& pairs) {
        if (target->kind != Node::Kind::Dict || pairs.size() % 2) fail("invalid dictionary");
        for (size_t i = 0; i < pairs.size(); i += 2) {
            if (pairs[i]->kind != Node::Kind::String) fail("non-string dictionary key");
            target->dict[pairs[i]->text] = pairs[i + 1];
        }
    }
    void memoPut(uint32_t index) { if (index > 1000000) fail("excessive memo index"); memo[index] = top(); }
    void memoGet(uint32_t index) { auto found = memo.find(index); if (found == memo.end()) fail("missing memo value"); stack.push_back(found->second); }
    std::vector<uint64_t> dimensions(const Value& value) {
        if (value->kind != Node::Kind::Tuple || value->items.size() > 32) fail("invalid tensor dimensions");
        std::vector<uint64_t> result;
        for (const auto& item : value->items) { if (item->kind != Node::Kind::Integer || item->integer < 0) fail("invalid tensor dimension"); result.push_back(uint64_t(item->integer)); }
        return result;
    }
    Value reduced(const Value& function, const Value& arguments) {
        const std::string name = function->text;
        if (name == "collections.OrderedDict" || name == "builtins.dict" || name == "__builtin__.dict") return make(Node::Kind::Dict);
        if (name.ends_with("._rebuild_tensor_v2") || name.ends_with("._rebuild_tensor")) {
            if (arguments->kind != Node::Kind::Tuple || arguments->items.size() < 4) fail("invalid tensor rebuild descriptor");
            const auto& args = arguments->items;
            if (args[0]->kind != Node::Kind::Storage || args[1]->kind != Node::Kind::Integer || args[1]->integer < 0) fail("invalid tensor storage");
            auto value = make(Node::Kind::Tensor);
            value->tensor.storage = args[0]->text; value->tensor.dtype = args[0]->dtype;
            value->tensor.offset = uint64_t(args[1]->integer);
            value->tensor.shape = dimensions(args[2]); value->tensor.stride = dimensions(args[3]);
            return value;
        }
        auto value = make(Node::Kind::Opaque); value->text = name; value->items = {arguments}; return value;
    }
public:
    explicit Reader(std::span<const std::byte> data) : bytes(data) { if (data.size() > 128000000) fail("metadata is too large"); }
    Value parse() {
        while (position < bytes.size()) {
            uint8_t code = read<uint8_t>();
            switch (code) {
                case 0x80: if (read<uint8_t>() > 5) fail("unsupported protocol"); break;
                case 0x95: { uint64_t count = read<uint64_t>(); if (count > bytes.size() - position) fail("invalid frame length"); break; }
                case '.': if (stack.size() != 1) fail("invalid final stack"); return pop();
                case '(': stack.push_back(make(Node::Kind::Mark)); break;
                case 'N': stack.push_back(make(Node::Kind::None)); break;
                case 0x88: case 0x89: { auto value = make(Node::Kind::Integer); value->integer = code == 0x88; stack.push_back(value); break; }
                case 'J': case 'K': case 'M': {
                    auto value = make(Node::Kind::Integer);
                    value->integer = code == 'J' ? int64_t(read<int32_t>()) : code == 'K' ? int64_t(read<uint8_t>()) : int64_t(read<uint16_t>());
                    stack.push_back(value); break;
                }
                case 0x8a: case 0x8b: {
                    size_t count = code == 0x8a ? read<uint8_t>() : read<uint32_t>();
                    if (count > 8) fail("integer exceeds int64");
                    auto raw = string(count); uint64_t number = 0;
                    for (size_t i = 0; i < count; ++i) number |= uint64_t(static_cast<uint8_t>(raw[i])) << (8 * i);
                    if (count && count < 8 && (static_cast<uint8_t>(raw.back()) & 128)) number |= UINT64_MAX << (count * 8);
                    auto value = make(Node::Kind::Integer); value->integer = int64_t(number); stack.push_back(value); break;
                }
                case 'I': case 'L': {
                    auto value = make(Node::Kind::Integer); auto text = line(); if (code == 'L' && text.ends_with('L')) text.pop_back();
                    value->integer = std::stoll(text); stack.push_back(value); break;
                }
                case 'G': string(8); stack.push_back(make(Node::Kind::Opaque)); break;
                case 'F': line(); stack.push_back(make(Node::Kind::Opaque)); break;
                case 'X': case 'T': case 0x8c: case 'U': case 0x8d: case 0x8e: {
                    size_t count = code == 0x8c || code == 'U' ? read<uint8_t>() : code == 0x8d || code == 0x8e ? size_t(read<uint64_t>()) : size_t(read<uint32_t>());
                    auto value = make(Node::Kind::String); value->text = string(count); stack.push_back(value); break;
                }
                case 'c': { auto value = make(Node::Kind::Global); auto module = line(); value->text = module + "." + line(); stack.push_back(value); break; }
                case 0x93: { auto name = pop(), module = pop(); auto value = make(Node::Kind::Global); value->text = module->text + "." + name->text; stack.push_back(value); break; }
                case '}': stack.push_back(make(Node::Kind::Dict)); break;
                case ']': stack.push_back(make(Node::Kind::List)); break;
                case ')': stack.push_back(make(Node::Kind::Tuple)); break;
                case 't': case 'l': { auto value = make(code == 't' ? Node::Kind::Tuple : Node::Kind::List); value->items = marked(); stack.push_back(value); break; }
                case 'd': { auto values = marked(); auto value = make(Node::Kind::Dict); pairs(value, values); stack.push_back(value); break; }
                case 0x85: sequence(Node::Kind::Tuple, 1); break;
                case 0x86: sequence(Node::Kind::Tuple, 2); break;
                case 0x87: sequence(Node::Kind::Tuple, 3); break;
                case 'a': { auto value = pop(); if (top()->kind != Node::Kind::List) fail("append target is not a list"); top()->items.push_back(value); break; }
                case 'e': { auto values = marked(); auto value = top(); if (value->kind != Node::Kind::List) fail("append target is not a list"); value->items.insert(value->items.end(), values.begin(), values.end()); break; }
                case 's': { auto value = pop(), key = pop(); pairs(top(), {key, value}); break; }
                case 'u': { auto values = marked(); pairs(top(), values); break; }
                case 'q': memoPut(read<uint8_t>()); break;
                case 'r': memoPut(read<uint32_t>()); break;
                case 0x94: memoPut(uint32_t(memo.size())); break;
                case 'h': memoGet(read<uint8_t>()); break;
                case 'j': memoGet(read<uint32_t>()); break;
                case 'p': memoPut(uint32_t(std::stoul(line()))); break;
                case 'g': memoGet(uint32_t(std::stoul(line()))); break;
                case 'R': { auto arguments = pop(), function = pop(); stack.push_back(reduced(function, arguments)); break; }
                case 0x81: { auto arguments = pop(), function = pop(); stack.push_back(reduced(function, arguments)); break; }
                case 0x92: { pop(); auto arguments = pop(), function = pop(); stack.push_back(reduced(function, arguments)); break; }
                case 'b': pop(); if (stack.empty()) fail("build target is missing"); break;
                case 'Q': {
                    auto descriptor = pop();
                    if (descriptor->kind != Node::Kind::Tuple || descriptor->items.size() < 5 || descriptor->items[0]->text != "storage") fail("unknown persistent storage");
                    auto value = make(Node::Kind::Storage); value->text = descriptor->items[2]->text; value->dtype = descriptor->items[1]->text;
                    stack.push_back(value); break;
                }
                case '0': pop(); break;
                case '1': marked(); break;
                case '2': stack.push_back(top()); break;
                default: throw std::runtime_error("Unsupported checkpoint metadata opcode: " + std::to_string(code));
            }
            if (stack.size() > 1000000) fail("value stack is too large");
        }
        fail("missing stop opcode");
    }
};
void tensors(const Value& value, const std::string& prefix, std::vector<CheckpointTensor>& out, std::set<const Node*>& path) {
    if (path.size() >= 128 || path.contains(value.get())) throw std::runtime_error("Cyclic or excessively nested checkpoint metadata");
    path.insert(value.get());
    if (value->kind == Node::Kind::Tensor) { auto tensor = value->tensor; tensor.name = prefix; out.push_back(std::move(tensor)); }
    else if (value->kind == Node::Kind::Dict) {
        for (const auto& [key, child] : value->dict) tensors(child, prefix.empty() ? key : prefix + "." + key, out, path);
    } else if (value->kind == Node::Kind::List || value->kind == Node::Kind::Tuple || value->kind == Node::Kind::Opaque) {
        for (const auto& child : value->items) tensors(child, prefix, out, path);
    }
    path.erase(value.get());
}
}
std::vector<CheckpointTensor> readCheckpointMetadata(std::span<const std::byte> bytes) {
    auto root = Reader(bytes).parse(); std::vector<CheckpointTensor> result; std::set<const Node*> path;
    tensors(root, "", result, path); return result;
}
}
