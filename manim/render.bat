@echo off
setlocal
cd /d "%~dp0.."
set "QUALITY=-qh"
if /I "%~1"=="preview" set "QUALITY=-ql"
python -m manim %QUALITY% --media_dir manim/media manim/cortical_film.py CorticalFilm
if errorlevel 1 exit /b 1
echo.
echo Finished. Find CorticalFilm.mp4 under manim\media\videos\cortical_film.
