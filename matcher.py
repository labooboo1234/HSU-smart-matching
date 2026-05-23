from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from datetime import date

model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')

# 보완 필요 역량별 추천 학습/자격증 매핑 (성장 가이드용)
# duration: 예상 학습 시간(짧은 휴리스틱), level: 입문 / 기본 / 심화
SKILL_RECOMMENDATIONS = {
    "개인정보보호": {"item": "CPPG 자격증",            "kind": "자격증", "gain": 12, "duration": "약 40시간", "level": "기본"},
    "정보보호":   {"item": "CPPG / 정보보안기사",     "kind": "자격증", "gain": 11, "duration": "약 60시간", "level": "기본"},
    "보안":      {"item": "정보보안기사 기초",        "kind": "자격증", "gain":  9, "duration": "약 40시간", "level": "입문"},
    "ERP":      {"item": "ERP정보관리사",            "kind": "자격증", "gain": 10, "duration": "약 30시간", "level": "입문"},
    "SQL":      {"item": "SQLD",                    "kind": "자격증", "gain":  9, "duration": "약 30시간", "level": "입문"},
    "데이터분석":  {"item": "ADsP (데이터분석 준전문가)", "kind": "자격증", "gain": 10, "duration": "약 40시간", "level": "기본"},
    "물류운영":   {"item": "물류관리사",              "kind": "자격증", "gain":  9, "duration": "약 50시간", "level": "기본"},
    "물류":      {"item": "물류관리사",              "kind": "자격증", "gain":  9, "duration": "약 50시간", "level": "기본"},
    "구매관리":   {"item": "구매·자재관리 실무",      "kind": "교육",   "gain":  9, "duration": "약 3시간",  "level": "입문"},
    "재고관리":   {"item": "SCM 기초 교육",          "kind": "교육",   "gain":  8, "duration": "약 4시간",  "level": "입문"},
    "원가절감":   {"item": "원가관리 회계 실무",      "kind": "교육",   "gain":  8, "duration": "약 6시간",  "level": "기본"},
    "회계":      {"item": "전산회계 1급",            "kind": "자격증", "gain":  9, "duration": "약 30시간", "level": "입문"},
    "마케팅":    {"item": "디지털마케팅 부트캠프",     "kind": "교육",   "gain": 10, "duration": "약 20시간", "level": "기본"},
    "SNS마케팅": {"item": "SNS광고마케터 1급",        "kind": "자격증", "gain":  8, "duration": "약 20시간", "level": "입문"},
    "콘텐츠기획": {"item": "콘텐츠기획 실습 과정",     "kind": "교육",   "gain":  8, "duration": "약 8시간",  "level": "입문"},
    "프로그래밍": {"item": "정보처리기사",            "kind": "자격증", "gain": 11, "duration": "약 80시간", "level": "기본"},
    "시스템구축": {"item": "정보처리기사",            "kind": "자격증", "gain": 10, "duration": "약 80시간", "level": "기본"},
    "IT":       {"item": "정보처리기사",             "kind": "자격증", "gain": 10, "duration": "약 80시간", "level": "기본"},
    "C언어":     {"item": "C/C++ 알고리즘 트레이닝",   "kind": "교육",   "gain":  9, "duration": "약 20시간", "level": "기본"},
    "컴퓨터공학": {"item": "정보처리기사",            "kind": "자격증", "gain": 10, "duration": "약 80시간", "level": "기본"},
    "전기전자":   {"item": "전기기능사 / 전자기사",   "kind": "자격증", "gain":  9, "duration": "약 60시간", "level": "기본"},
    "경영기획":   {"item": "경영전략 케이스 스터디",   "kind": "교육",   "gain":  9, "duration": "약 6시간",  "level": "기본"},
    "경영관리":   {"item": "재무·전략 기획 실무",     "kind": "교육",   "gain":  8, "duration": "약 6시간",  "level": "기본"},
    "금융지식":   {"item": "금융 3종 (펀드·증권·파생)", "kind": "자격증", "gain": 10, "duration": "약 30시간", "level": "기본"},
    "통계분석":   {"item": "ADsP / R·Python 통계",   "kind": "자격증", "gain":  9, "duration": "약 30시간", "level": "기본"},
    "영업":      {"item": "B2B 세일즈 트레이닝",      "kind": "교육",   "gain":  8, "duration": "약 4시간",  "level": "입문"},
    "B2B영업":   {"item": "B2B 세일즈 트레이닝",      "kind": "교육",   "gain":  9, "duration": "약 4시간",  "level": "입문"},
    "영업관리":   {"item": "영업관리 케이스 스터디",   "kind": "교육",   "gain":  8, "duration": "약 5시간",  "level": "입문"},
    "운전면허":   {"item": "1종 보통 운전면허",       "kind": "자격증", "gain":  6, "duration": "약 30일",  "level": "입문"},
    "커뮤니케이션": {"item": "비즈니스 커뮤니케이션 워크숍", "kind": "교육", "gain":  6, "duration": "약 2시간",  "level": "입문"},
    "문서작성":   {"item": "MS Office 실무",         "kind": "교육",   "gain":  6, "duration": "약 4시간",  "level": "입문"},
    "영어":      {"item": "OPIc IH 이상 / TOEIC Speaking", "kind": "어학", "gain":  7, "duration": "약 8주",   "level": "기본"},
    "중국어":    {"item": "HSK 4급 이상",            "kind": "어학",   "gain":  6, "duration": "약 12주",  "level": "기본"},
    "엑셀":      {"item": "컴퓨터활용능력 1급",        "kind": "자격증", "gain":  7, "duration": "약 20시간", "level": "기본"},
    "파워포인트": {"item": "PPT 비즈니스 활용",       "kind": "교육",   "gain":  5, "duration": "약 3시간",  "level": "입문"},
    "일러스트":   {"item": "Adobe Illustrator 기초", "kind": "교육",   "gain":  6, "duration": "약 6시간",  "level": "입문"},
    "상품기획":   {"item": "상품기획 부트캠프",       "kind": "교육",   "gain":  8, "duration": "약 12시간", "level": "기본"},
    "트렌드분석": {"item": "시장조사 방법론 강좌",     "kind": "교육",   "gain":  7, "duration": "약 6시간",  "level": "기본"},
    "시장조사":   {"item": "시장조사 방법론 강좌",     "kind": "교육",   "gain":  7, "duration": "약 6시간",  "level": "기본"},
    "신용보증":   {"item": "공공기관 NCS 직무 학습",   "kind": "교육",   "gain":  8, "duration": "약 10시간", "level": "기본"},
    "소상공인지원": {"item": "소상공인 정책금융 이해", "kind": "교육",   "gain":  7, "duration": "약 4시간",  "level": "입문"},
    "행정":      {"item": "공공기관 NCS 행정",       "kind": "교육",   "gain":  7, "duration": "약 8시간",  "level": "입문"},
    "생명":      {"item": "생명과학 일반",            "kind": "교육",   "gain":  6, "duration": "약 6시간",  "level": "입문"},
    "생물":      {"item": "생명과학 일반",            "kind": "교육",   "gain":  6, "duration": "약 6시간",  "level": "입문"},
    "제약공학":   {"item": "제약산업 이해 강좌",       "kind": "교육",   "gain":  7, "duration": "약 4시간",  "level": "입문"},
    "의학지식":   {"item": "기초의학 / MR 교육",      "kind": "교육",   "gain":  7, "duration": "약 8시간",  "level": "입문"},
    "공장자동화": {"item": "PLC·자동화 기초",        "kind": "교육",   "gain":  7, "duration": "약 10시간", "level": "기본"},
    "센서":      {"item": "센서공학 기초",            "kind": "교육",   "gain":  6, "duration": "약 6시간",  "level": "입문"},
    "제조업":    {"item": "제조업 비즈니스 이해",     "kind": "교육",   "gain":  6, "duration": "약 4시간",  "level": "입문"},
    "법학":      {"item": "법무 기초 / 컴플라이언스 입문", "kind": "교육", "gain":  8, "duration": "약 8시간",  "level": "입문"},
    "CPPG":     {"item": "CPPG 자격증",             "kind": "자격증", "gain": 12, "duration": "약 40시간", "level": "기본"},
    "CISA":     {"item": "CISA 자격증",             "kind": "자격증", "gain": 12, "duration": "약 80시간", "level": "심화"},
}


def _score_label(score: float) -> dict:
    """점수를 자연어 해석으로 변환 (LinkedIn/Handshake 톤)"""
    if score >= 75:
        return {"text": "지원 가능성 매우 높음", "level": "high",
                "hint": "현재 역량 기준 적극 지원 권장"}
    if score >= 60:
        return {"text": "지원 가능성 높음", "level": "high",
                "hint": "관심 직무와 높은 연관성"}
    if score >= 45:
        return {"text": "관심 직무와 연관성 있음", "level": "mid",
                "hint": "강점을 부각해 지원 가능"}
    if score >= 30:
        return {"text": "보완 시 적합도 상승 가능", "level": "mid",
                "hint": "추천 역량 학습 후 재검토"}
    return {"text": "다른 직무 탐색 권장", "level": "low",
            "hint": "현재 프로필과 거리가 있는 직무"}

def filter_active_jobs(jobs):
    today = date.today()
    return [
        job for job in jobs
        if date.fromisoformat(job['deadline']) >= today
    ]

def get_urgency(deadline_str):
    today = date.today()
    days_left = (date.fromisoformat(deadline_str) - today).days
    if days_left < 0:
        return {"label": "⚫ 모집 종료", "days": days_left}
    if days_left <= 3:
        return {"label": "🔴 마감 임박", "days": days_left}
    elif days_left <= 7:
        return {"label": "🟡 1주일 이내", "days": days_left}
    else:
        return {"label": "🟢 지원 가능", "days": days_left}

def get_job_status(deadline_str):
    """active(모집중) / expired(마감) — 마감 공고도 커리어 탐색 데이터로 유지"""
    today = date.today()
    deadline = date.fromisoformat(deadline_str)
    return "active" if deadline >= today else "expired"

def build_student_text(student, onboarding=None):
    """
    온보딩 입력값(희망 직무, 고용형태)이 있으면
    가중치를 높이기 위해 텍스트에 반복 삽입
    """
    parts = [
        f"전공 {student['major']}",
        f"수강과목 {' '.join(student['courses'])}",
        f"자격증 {' '.join(student['certificates'])}",
        f"관심분야 {student['interest']}"
    ]

    if onboarding:
        # 희망 직무는 2번 반복 → 매칭 가중치 상승
        if onboarding.get('desired_roles'):
            roles_text = ' '.join(onboarding['desired_roles'])
            parts.append(f"희망직무 {roles_text}")
            parts.append(f"희망직무 {roles_text}")  # 가중치용 반복

        # 고용형태
        if onboarding.get('job_type'):
            parts.append(f"고용형태 {onboarding['job_type']}")

        # 희망 지역
        if onboarding.get('location'):
            parts.append(f"희망근무지 {onboarding['location']}")

    return " ".join(parts)

def build_job_text(job):
    return " ".join([
        f"직무 {job['title']}",
        f"요구역량 {' '.join(job['required'])}",
        f"우대조건 {' '.join(job['preferred'])}",
        f"설명 {job['description']}"
    ])

def get_skill_match(student, job):
    student_keywords = set(
        student['courses'] +
        student['certificates'] +
        student['interest'].split()
    )
    met, unmet = [], []
    for req in job['required'] + job['preferred']:
        if any(req in k or k in req for k in student_keywords):
            met.append(req)
        else:
            unmet.append(req)
    return met, unmet

def generate_reason(student, job, score, met_skills, onboarding=None):
    """AI 추천 이유 — 자연스러운 1~2문장의 추천 사유 (시스템 메시지 톤 ↓)"""
    # 취업전담교수 추천채용은 별도 톤으로 우선 안내
    if job.get('source') == 'professor':
        prof = job.get('professor', '담당')
        head_pro = (f"{student['major']} 프로필이 {job['company']}의 직무 요건과 부합하여 "
                    f"{prof} 교수님의 추천 라인에 포함된 공고입니다")
        if job.get('mentoring'):
            tail_pro = (f"입사 전 {prof} 교수님의 1차 비대면 인터뷰와 자기소개서 첨삭을 거쳐 "
                        f"경쟁력 있는 지원이 가능합니다.")
        else:
            tail_pro = "교내 추천 트랙으로 진행되어 일반 지원 대비 검토 단계가 단축됩니다."
        return f"{head_pro}. {tail_pro}"

    course_matches = [
        s for s in met_skills
        if any(s in c or c in s for c in student['courses'])
    ]
    cert_matches = [
        s for s in met_skills
        if any(s in c or c in s for c in student['certificates'])
    ]
    # 직무 키워드(타이틀 첫 토큰)
    job_keyword = job['title'].split('(')[0].split()[0]

    # 핵심 문장 — 학생 강점 + 직무 연결
    if course_matches:
        head = (f"{student['major']} 전공과 {'·'.join(course_matches[:2])} 학습 이력이 "
                f"{job_keyword} 직무와 높은 연관성을 보입니다")
    elif cert_matches:
        head = (f"보유 자격증 {cert_matches[0]}과(와) {student['major']} 전공이 "
                f"{job_keyword} 직무 요건에 부합합니다")
    elif met_skills:
        head = (f"{student['major']} 전공 기반의 {met_skills[0]} 역량이 "
                f"{job_keyword} 직무와 잘 연결됩니다")
    else:
        head = (f"{student['major']} 프로필 기준 {job_keyword} 직무와의 "
                f"의미적 적합도가 확인되었습니다")

    # 부가 — 희망 직무 가중치가 있다면 자연스럽게 한 줄
    extra = ""
    if onboarding and onboarding.get('desired_roles'):
        for role in onboarding['desired_roles']:
            if role in job['title'] or role in job['description']:
                extra = f" 희망 직무 '{role}'와의 매칭이 반영되었습니다."
                break

    # 점수대별 톤 (행동 유도형 마무리)
    if score >= 70:
        tail = "현재 역량 기준으로 충분한 지원 경쟁력을 갖추고 있습니다."
    elif score >= 50:
        tail = "강점을 부각하면 경쟁력 있는 지원이 가능합니다."
    else:
        tail = "추천 학습으로 적합도를 끌어올리면 더 유리한 지원이 가능합니다."

    return f"{head}.{extra} {tail}"


def get_score_breakdown(student, job, score, met_skills, unmet_skills, onboarding=None):
    """
    Explainable AI — 점수 기여도를 분해해 카드형 UI로 보여주기 위한 배열.
    각 항목은 {label, delta, type: 'pos'|'neg'}.
    절대값의 합이 score 근처가 되도록 휴리스틱하게 산출.
    """
    items = []

    # 1) 전공 적합도
    major_stem = (student['major']
                  .replace('학과', '').replace('전공', '').replace('학부', ''))
    if (major_stem and (major_stem in job['description']
                        or any(major_stem in p for p in job['preferred']))):
        items.append({"label": f"전공 적합도 ({student['major']})",
                      "delta": 25, "type": "pos"})
    else:
        items.append({"label": f"전공 의미 유사도 ({student['major']})",
                      "delta": 15, "type": "pos"})

    # 2) 수강과목 매칭
    course_hits = []
    pool = job['required'] + job['preferred'] + [job['description']]
    for c in student['courses']:
        if any(c in p or (len(c) >= 2 and c in p) for p in pool):
            course_hits.append(c)
    if course_hits:
        items.append({
            "label": f"수강과목 매칭 · {', '.join(course_hits[:2])}",
            "delta": min(20, 8 + 4 * len(course_hits)),
            "type": "pos",
        })

    # 3) 자격증 매칭
    cert_hits = []
    for c in student['certificates']:
        head = c.split()[0] if c else c
        if any(head in p for p in job['required'] + job['preferred'] + [job['description']]):
            cert_hits.append(c)
    if cert_hits:
        items.append({
            "label": f"자격증 보유 · {cert_hits[0]}",
            "delta": 10,
            "type": "pos",
        })

    # 4) 관심분야 일치
    interest_words = [w for w in student.get('interest', '').split() if len(w) >= 2]
    interest_hits = [w for w in interest_words if w in job['description']]
    if interest_hits:
        items.append({
            "label": f"관심 분야 일치 · {', '.join(interest_hits[:2])}",
            "delta": 12,
            "type": "pos",
        })

    # 5) 희망 직무 일치 (온보딩)
    if onboarding and onboarding.get('desired_roles'):
        for role in onboarding['desired_roles']:
            if role in job['title'] or role in job['description']:
                items.append({
                    "label": f"희망 직무 가중치 · {role}",
                    "delta": 8,
                    "type": "pos",
                })
                break

    # 5.5) 취업전담교수 추천 — 1:1 멘토링·합격 실적이 가중치로 반영됨
    if job.get('source') == 'professor':
        prof_name = job.get('professor', '담당')
        items.append({
            "label": f"취업전담교수 추천 · {prof_name} 교수님",
            "delta": 10,
            "type": "pos",
        })

    # 6) 보완 필요 (negative) — 가장 임팩트 큰 1~2개만
    if unmet_skills:
        head = unmet_skills[0]
        items.append({
            "label": f"보완 필요 · {head}",
            "delta": -10,
            "type": "neg",
        })
        if len(unmet_skills) >= 3:
            items.append({
                "label": f"추가 보완 · {unmet_skills[1]} / {unmet_skills[2]}",
                "delta": -8,
                "type": "neg",
            })

    return items


def get_growth_guide(student, job, unmet_skills):
    """성장 가이드 — 보완 필요 역량에 매칭되는 추천 학습·자격증 (최대 3개)"""
    seen = set()
    guides = []
    student_certs = set(
        c.split()[0] if c else c for c in student.get('certificates', [])
    )
    for skill in unmet_skills:
        rec = SKILL_RECOMMENDATIONS.get(skill)
        if not rec:
            # 부분 매칭 시도
            for key, value in SKILL_RECOMMENDATIONS.items():
                if key in skill or skill in key:
                    rec = value
                    break
        if not rec:
            continue
        if rec["item"] in seen:
            continue
        # 이미 보유한 자격증이면 스킵
        head = rec["item"].split()[0]
        if head in student_certs:
            continue
        seen.add(rec["item"])
        guides.append({
            "skill": skill,
            "item": rec["item"],
            "kind": rec["kind"],
            "expected_gain": rec["gain"],
            "duration": rec.get("duration", ""),
            "level": rec.get("level", ""),
        })
        if len(guides) >= 3:
            break
    return guides

def match_student_to_jobs(student, jobs, onboarding=None):
    # 마감 공고도 "커리어 탐색 데이터"로 유지 — 필터링하지 않고 status 플래그로 구분
    student_text = build_student_text(student, onboarding)
    student_vector = model.encode([student_text])
    results = []

    for job in jobs:
        job_text = build_job_text(job)
        job_vector = model.encode([job_text])
        score = round(
            float(cosine_similarity(student_vector, job_vector)[0][0]) * 100, 1
        )
        met, unmet = get_skill_match(student, job)
        reason = generate_reason(student, job, score, met, onboarding)
        breakdown = get_score_breakdown(student, job, score, met, unmet, onboarding)
        growth = get_growth_guide(student, job, unmet)
        interpretation = _score_label(score)
        status = get_job_status(job['deadline'])

        results.append({
            "job_id": job['id'],
            "company": job['company'],
            "title": job['title'],
            "deadline": job['deadline'],
            "urgency": get_urgency(job['deadline']),
            "status": status,                      # "active" or "expired"
            "match_score": score,
            "interpretation": interpretation,
            "met_skills": met,
            "unmet_skills": unmet,
            "reason": reason,
            "score_breakdown": breakdown,
            "growth_guide": growth,
            "location": job.get('location'),
            "job_type": job.get('job_type'),
            "new_grad_ok": job.get('new_grad_ok', False),
            "tags": job.get('tags', []),
            "url": job.get('url', 'https://career.hansung.ac.kr'),
            # ── 추천 출처 (campus / professor) ──
            "source": job.get('source', 'campus'),
            "professor": job.get('professor'),
            "professor_email": job.get('professor_email'),
            "consultant_name": job.get('consultant_name'),
            "consultant_email": job.get('consultant_email'),
            "center_phone": job.get('center_phone'),
            "highlight": job.get('highlight'),
            "mentoring": job.get('mentoring', False),
            "apply_method": job.get('apply_method'),
            "external_apply_urls": job.get('external_apply_urls', []),
        })

    # 정렬 — active(모집중)가 항상 expired(마감)보다 위
    # 같은 status 내에서는: 교수 추천 + 적합도 60+ 우선, 그 다음 match_score 내림차순
    def sort_key(r):
        status_rank = 1 if r['status'] == 'active' else 0   # active 먼저
        prof_priority = 1 if (r['source'] == 'professor' and r['match_score'] >= 60) else 0
        return (status_rank, prof_priority, r['match_score'])
    results.sort(key=sort_key, reverse=True)
    return results
