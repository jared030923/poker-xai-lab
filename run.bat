@echo off
rem 더블클릭하면: (처음 한 번) 가상환경 만들고 라이브러리 설치 → 데모 서버 실행 → 브라우저 열기
chcp 65001 >nul
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [1/2] 처음 실행: 가상환경을 만들고 라이브러리를 설치합니다. 몇 분 걸립니다.
    where py >nul 2>nul && (py -3 -m venv .venv) || (python -m venv .venv)
    if not exist ".venv\Scripts\python.exe" (
        echo 파이썬을 찾지 못했습니다. https://www.python.org 에서 Python 3.12를 설치하고
        echo 설치 화면에서 "Add python.exe to PATH"를 체크한 뒤 다시 실행하세요.
        pause & exit /b 1
    )
    ".venv\Scripts\python.exe" -m pip install --upgrade pip
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt || (
        echo 라이브러리 설치에 실패했습니다. 위 오류 메시지를 확인하세요.
        rmdir /s /q .venv
        pause & exit /b 1
    )
)

echo [2/2] 데모 서버를 켭니다. 이 창을 닫으면 데모가 꺼집니다.
start "" http://localhost:8000
".venv\Scripts\python.exe" -m uvicorn app.main:app --port 8000
pause
