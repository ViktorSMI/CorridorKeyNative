# CorridorKey Native

Нативный C++20 + CUDA OpenFX-плагин для хромакея (green/blue screen) в **DaVinci Resolve**, запускающий модель **CorridorKey 2.0** напрямую через системный драйвер NVIDIA (`nvcuda.dll`) без Python, PyTorch, ONNX Runtime и сторонних DLL.

## Сборка из исходников (Windows x64)

Требуется: **Visual Studio 2022 (C++20)** и **CUDA Toolkit 12.8+** (DaVinci Resolve для сборки не нужен — заголовки OpenFX уже в репозитории).

```powershell
# Базовая сборка (шим + ядро + установщик)
pwsh -NoProfile -ExecutionPolicy Bypass -File .\Build.ps1

# Полная сборка + проверка импортов + CPU и GPU тесты + упаковка dist\
pwsh -NoProfile -ExecutionPolicy Bypass -File .\Build.ps1 -Checks -Tools -Package -VerifyImports

# Локальная установка собранной версии
.\bin\CorridorKeySetup.exe --install-local .\ofx
```

## Лицензии и источники

- Определения и веса модели CorridorKey 2.0 опубликованы [Corridor Digital](https://github.com/nikopueringer/CorridorKey2.0) (см. `licenses/CorridorKey-LICENSE.txt`).
- Происхождение базовых PTX-ядер указано в `Engine/Gpu/Kernels/ORIGIN.txt`.
- Заголовочные файлы OpenFX распространяются под лицензией BSD-3-Clause (`third_party/openfx/LICENSE.txt`).
