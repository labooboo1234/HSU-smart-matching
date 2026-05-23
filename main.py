from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import List, Optional
from data import students, jobs
from matcher import match_student_to_jobs

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)

# 온보딩 데이터 임시 저장 (세션 대용)
onboarding_store = {}

class OnboardingData(BaseModel):
    student_id: int
    job_type: Optional[str] = None        # 인턴십 / 정규직 / 계약직 / 아르바이트
    desired_roles: Optional[List[str]] = []  # 희망 직무 목록
    location: Optional[str] = None        # 희망 근무지

class LoginData(BaseModel):
    student_id: str   # 학번 (예: "2431001")
    password: str

@app.post("/login")
def login(data: LoginData):
    student = next(
        (s for s in students
         if s.get("student_id") == data.student_id
         and s.get("password") == data.password),
        None
    )
    if not student:
        return {"ok": False, "error": "학번 또는 비밀번호가 올바르지 않습니다"}
    return {
        "ok": True,
        "id": student["id"],
        "student_id": student["student_id"],
        "name": student["name"],
        "major": student["major"],
        "courses": student["courses"],
        "certificates": student["certificates"],
        "interest": student["interest"]
    }

@app.get("/students")
def get_students():
    return [{"id": s["id"], "name": s["name"],
             "major": s["major"]} for s in students]

@app.get("/students/{student_id}")
def get_student_detail(student_id: int):
    student = next((s for s in students if s["id"] == student_id), None)
    if not student:
        return {"error": "학생을 찾을 수 없습니다"}
    return {
        "id": student["id"],
        "name": student["name"],
        "major": student["major"],
        "courses": student["courses"],
        "certificates": student["certificates"],
        "interest": student["interest"]
    }

@app.post("/onboarding")
def save_onboarding(data: OnboardingData):
    """온보딩 데이터 저장"""
    onboarding_store[data.student_id] = {
        "job_type": data.job_type,
        "desired_roles": data.desired_roles,
        "location": data.location
    }
    return {"status": "saved", "data": onboarding_store[data.student_id]}

@app.get("/match/{student_id}")
def get_match(student_id: int):
    student = next((s for s in students if s["id"] == student_id), None)
    if not student:
        return {"error": "학생을 찾을 수 없습니다"}

    # 온보딩 데이터가 있으면 매칭에 반영
    onboarding = onboarding_store.get(student_id)

    return {
        "student_name": student["name"],
        "student_major": student["major"],
        "onboarding": onboarding,
        "matches": match_student_to_jobs(student, jobs, onboarding)
    }

app.mount("/", StaticFiles(directory=".", html=True), name="static")
