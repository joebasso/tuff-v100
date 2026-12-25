@echo off
rem Tuff: builds bin\basalt.exe for Mistral 5 Nano on a Tesla V100 (Windows x64). Usage: build-windows.cmd [parallel jobs, default 6] [tests]
setlocal
cd /d "%~dp0"
set "JOBS=%~1"
if "%JOBS%"=="" set "JOBS=6"
set "TESTS=OFF"
if /I "%~2"=="tests" set "TESTS=ON"

set "PATH=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer;%PATH%"
where vswhere >nul 2>&1 || (echo Visual Studio 2022 with "Desktop development with C++" is needed.& exit /b 1)
set "VS="
for /f "usebackq delims=" %%i in (`vswhere -latest -version "[17.0,18.0)" -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VS=%%i"
if not defined VS echo Visual Studio 2022 with "Desktop development with C++" was not found.& exit /b 1
call "%VS%\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1

rem CUDA 12.6 to 12.9: CUDA 13 has no Volta support. Set CUDA12 to use a toolkit in another folder.
if not defined CUDA12 for %%v in (12.6 12.7 12.8 12.9) do if exist "%ProgramFiles%\NVIDIA GPU Computing Toolkit\CUDA\v%%v\bin\nvcc.exe" set "CUDA12=%ProgramFiles%\NVIDIA GPU Computing Toolkit\CUDA\v%%v"
if not defined CUDA12 echo The CUDA toolkit 12.6, 12.7, 12.8 or 12.9 is needed.& exit /b 1
set "CUDA_PATH=%CUDA12%"
set "PATH=%CUDA12%\bin;%PATH%"
echo Visual Studio: %VS%
echo CUDA:          %CUDA12%

cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=70 -DBASALT_MODELS=mistral5 -DBASALT_PYTHON_ENV=OFF -DBUILD_TESTING=%TESTS% || exit /b 1
if "%TESTS%"=="ON" (
  cmake --build build --parallel %JOBS% --target basalt mistral5_compact_test mistral5_dense16_test || exit /b 1
) else (
  cmake --build build --parallel %JOBS% --target basalt || exit /b 1
)
if not exist bin\basalt.exe echo The build ended without bin\basalt.exe.& exit /b 1
echo Built: %~dp0bin\basalt.exe
