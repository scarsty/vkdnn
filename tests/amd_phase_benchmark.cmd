@echo off
setlocal
rem Build with VKDNN_WINDOW_TIMING=ON. No framework code is linked into vkdnn.
pushd "%~dp0..\build\amd-pair" || exit /b 1
if "%ROCM101_ROOT%"=="" set "ROCM101_ROOT=%LOCALAPPDATA%\ROCm-10.1-vkdnn"
if "%NCNN_ROOT%"=="" set "NCNN_ROOT=%CD%\ncnn-20261020-windows-vs2022-shared\x64"
if "%VK_LAYER_PATH%"=="" set "VK_LAYER_PATH=%CD%\validation"
if not exist phase101\db mkdir phase101\db
if not exist "%VK_LAYER_PATH%\VkLayer_khronos_validation.json" exit /b 2
for %%F in (amdhip64_7.dll amd_comgr.dll AMD.ROCM.Comgr.MANIFEST) do copy /y "%ROCM101_ROOT%\bench10\%%F" phase101\ >nul || exit /b 2
copy /y ..\release-amd-ninja\vkdnn.dll phase101\ >nul || exit /b 2
where cl >nul 2>&1 || call "C:\Program Files\Microsoft Visual Studio\18\Insiders\VC\Auxiliary\Build\vcvars64.bat" >nul
cl /O2 /EHsc /std:c++17 /MD /DPHASE_NCNN /I..\..\include /I"%NCNN_ROOT%\include\ncnn" ..\..\tests\amd_phase_benchmark.cpp ..\release-amd-ninja\vkdnn.lib "%NCNN_ROOT%\lib\ncnn.lib" /Fe:phase101\amd_phase_benchmark.exe || exit /b 3
cd phase101
set "ROCM_PATH=%ROCM101_ROOT%\sdk"
set "HIP_PATH=%ROCM_PATH%"
set "PATH=%CD%;%ROCM_PATH%\bin;%NCNN_ROOT%\bin;%PATH%"
set "MIOPEN_USER_DB_PATH=%CD%\db"
set "MIOPEN_FIND_MODE=NORMAL"
set "VK_LOADER_LAYERS_DISABLE=VK_LAYER_OBS_HOOK,VK_LAYER_GAMEPP"
set "VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation"
if /i "%~1"=="timing" set "VK_INSTANCE_LAYERS="
if /i "%~1"=="validation" set "VK_LOADER_DEBUG=layer"
amd_phase_benchmark.exe "%~dp0amd_phase_focus.csv"
set "RC=%ERRORLEVEL%"
popd
exit /b %RC%
