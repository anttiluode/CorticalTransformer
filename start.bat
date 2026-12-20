@echo off
setlocal
set OPENBLAS_NUM_THREADS=1
python -m unittest -v
if errorlevel 1 exit /b 1
python experiment.py --variants lattice independent softmax stack no_recode no_feedback feedforward dense --seeds 0 1 2 --train-steps 400 --batch 48 --eval-size 384 %*
endlocal
