# CorridorKey Native

Нативный C++20 + CUDA OpenFX-плагин для хромакея (green/blue screen) в **DaVinci Resolve**, запускающий модель **CorridorKey 2.0** напрямую через системный драйвер NVIDIA (`nvcuda.dll`) без Python, PyTorch, ONNX Runtime и сторонних DLL.

- **Один статический импорт**: и загрузчик `CorridorKeyNative.ofx`, и ядро `CorridorKeyCore.dll` статически импортируют только `KERNEL32.dll`.
- **GPU-архитектуры**: встроенные cubin-ядра `sm_80` (RTX 30/40) и `sm_120` (RTX 50) + нативный OpenFX CUDA Zero-Copy пайплайн для DaVinci Resolve.
- **Установка без прав администратора**: `%LOCALAPPDATA%\CorridorKeyNative` + пользовательский `OFX_PLUGIN_PATH`.
- **Лёгкие обновления (~1.5 МБ)**: вечный шим `CorridorKeyNative.ofx` + версионированное ядро `core\vX.Y.Z\CorridorKeyCore.dll` с автоматическим откатом.
- **Автозагрузка и BF16-оптимизация весов**: установщик сам скачивает официальные веса с HuggingFace / Google Storage с проверкой SHA-256 и оптимизирует их на C++ в BF16 (~2.38 GiB, без потери качества).

---

## Быстрая установка (без прав администратора)

1. Скачайте **`CorridorKeySetup-vX.Y.Z-win64.exe`** из раздела [Releases](../../releases/latest).
2. Запустите `CorridorKeySetup.exe`:
   - установит шим и последнюю версию ядра в `%LOCALAPPDATA%\CorridorKeyNative`;
   - зарегистрирует пользовательскую переменную `OFX_PLUGIN_PATH` (без UAC и `C:\Program Files`);
   - скачает оригинальные веса моделей с проверкой SHA-256 и за пару секунд оптимизирует их в BF16 (~2.38 GiB), удалив временные исходники.
3. Перезапустите **DaVinci Resolve** и добавьте эффект **CorridorKey Native**.

### Обновление прямо из DaVinci Resolve

В группе **Updates & Models**:
- **Check for Updates** — проверяет последний релиз на GitHub Releases;
- **Install Update** — скачивает и активирует свежее ядро (~1.5 МБ) прямо при открытом Resolve (применится после перезапуска Resolve);
- **Download & Optimize Models** — догружает и оптимизирует веса в BF16, если они ещё не скачаны.

### Полезные флаги CLI (`CorridorKeyUpdater.exe` / `CorridorKeySetup.exe`)

```powershell
CorridorKeyUpdater.exe --check                  # Проверить наличие новой версии
CorridorKeyUpdater.exe --update                 # Скачать и активировать новое ядро
CorridorKeyUpdater.exe --install-models         # Скачать оригинальные веса и сжать в BF16
CorridorKeyUpdater.exe --proxy http://127.0.0.1:7890 --install-models
CorridorKeyUpdater.exe --uninstall              # Убрать OFX_PLUGIN_PATH (сохранив модели)
```

---

## Структура проекта

- `Core/OfxShim.cpp` — вечный OFX-загрузчик (`CorridorKeyNative.ofx`), подгружающий активное версионированное ядро с автооткатом.
- `Core/OfxPlugin.cpp` — OpenFX-интеграция с DaVinci Resolve (CUDA Zero-Copy, `Process Shot`, `Live`, UI и обновления).
- `Features/Keying/` — `Keyer` (инференс, батчинг, CUDA Graphs) и `ShotCache` (RAM + асинхронный дисковый OpenEXR-кэш).
- `Engine/` — нативный GPU-движок, слои, модели и PTX/CUDA-ядра (`Engine/Gpu/Kernels/`, `Engine/Image/PixelKernels.cu`).
- `tools/Updater/CorridorKeySetup.cpp` — безадминный установщик, GitHub Releases апдейтер и загрузчик/оптимизатор весов.
- `tools/Weights/WeightOptimizer.cpp` — нативный C++ конвертер и BF16-оптимизатор весов.
- `third_party/openfx/include/` — официальные заголовочные файлы OpenFX 1.4 / GPU Render (BSD-3-Clause).
- `.github/workflows/ci-release.yml` — CI/CD: сборка, проверка `KERNEL32.dll`-импортов, CPU-тесты и автоматический релиз на каждый коммит в `main`.

---

## Сборка из исходников (Windows x64)

Требуется: **Visual Studio 2022 (C++20)** и **CUDA Toolkit 12.8+** (DaVinci Resolve для сборки не нужен — заголовки OpenFX уже в репозитории).

```powershell
# Базовая сборка (шим + ядро + установщик)
pwsh -NoProfile -ExecutionPolicy Bypass -File .\Build.ps1

# Полная сборка + проверка импортов + CPU и GPU тесты + упаковка dist\
pwsh -NoProfile -ExecutionPolicy Bypass -File .\Build.ps1 -Checks -Tools -Package -VerifyImports

# Локальная безадминная установка собранной версии
.\bin\CorridorKeySetup.exe --install-local .\ofx
```

---

## Лицензии и источники

- Определения и веса модели CorridorKey 2.0 опубликованы [Corridor Digital](https://github.com/nikopueringer/CorridorKey2.0) (см. `licenses/CorridorKey-LICENSE.txt`).
- Происхождение базовых PTX-ядер указано в `Engine/Gpu/Kernels/ORIGIN.txt`.
- Заголовочные файлы OpenFX распространяются под лицензией BSD-3-Clause (`third_party/openfx/LICENSE.txt`).
