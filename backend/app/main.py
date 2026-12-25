import os
import re
import json
import uuid
import hmac
import hashlib
import secrets
from datetime import datetime, timezone
from collections import Counter
from contextlib import asynccontextmanager
from typing import Optional

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from pydantic import BaseModel, Field
from fastapi.middleware.cors import CORSMiddleware
from pypdf import PdfReader
from io import BytesIO

load_dotenv()

STOPWORDS = set('a an and are as at be by for from has have in into is it its of on or our that the their this to we will with you your who looking role work working team candidate ability experience knowledge skills strong including using use required preferred responsibilities requirements'.split())


def tokens(text: str) -> list[str]:
    words = re.findall(r"[a-zA-Z][a-zA-Z+#.]{1,}", text.lower())
    return [w for w in words if w not in STOPWORDS and len(w) > 2]


def extract_pdf(data: bytes) -> str:
    try:
        reader = PdfReader(BytesIO(data))
        if reader.is_encrypted:
            raise ValueError('This PDF is password protected. Please upload an unlocked copy.')
        text = '\n'.join(page.extract_text() or '' for page in reader.pages)
        if not text.strip():
            raise ValueError('No selectable text was found. Please upload a text-based PDF rather than a scanned image.')
        return text[:50000]
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError('The uploaded file could not be read as a PDF.') from exc


def fallback_analysis(resume: str, job: str) -> dict:
    resume_tokens = set(tokens(resume))
    job_counts = Counter(tokens(job))
    # Keep frequently mentioned terms and useful technical phrases; avoid an arbitrary giant list.
    important = [word for word, count in job_counts.most_common(35) if count >= 1]
    matched = [word for word in important if word in resume_tokens]
    missing = [word for word in important if word not in resume_tokens]
    coverage = round((len(matched) / max(len(important), 1)) * 100)
    score = max(8, min(98, round(coverage * 0.78 + min(len(resume_tokens) / 5, 22))))
    improvements = []
    for skill in missing[:5]:
        improvements.append(f"If you have practical experience with {skill}, add a concise bullet describing the project or task where you used it and the outcome you achieved.")
    if not improvements:
        improvements = [
            'Make your most relevant project or work experience prominent near the top of your CV.',
            'Use measurable outcomes where possible, such as time saved, users supported or features delivered.',
            'Tailor your professional summary to reflect the responsibilities and level of this role.'
        ]
    return {
        'match_score': score,
        'keyword_score': coverage,
        'match_label': 'Strong match' if score >= 75 else 'Good potential' if score >= 50 else 'Opportunity to improve',
        'summary': 'Your resume shares several terms with this role. Review the gaps below and make relevant experience easier for a recruiter to identify.' if score >= 50 else 'There are some differences between the language in your CV and this role. Use the suggestions below to highlight relevant transferable experience.',
        'matched_skills': matched[:12],
        'missing_skills': missing[:12],
        'improvements': improvements,
        'resume_summary': 'Local keyword analysis was used. Add an OpenAI or Gemini API key to enable richer AI-generated feedback.'
    }


def llm_analysis(resume: str, job: str) -> Optional[dict]:
    provider = os.getenv('LLM_PROVIDER', 'openai').lower()
    prompt = f'''You are an expert resume analyst. Compare the candidate resume to the job description. Do not invent candidate experience or claim a skill is present unless the resume supports it. Return ONLY valid JSON with keys: match_score (integer 0-100), keyword_score (integer 0-100), match_label (short string), summary (2 sentences max), matched_skills (array of strings), missing_skills (array of strings), improvements (array of 4-6 concise actionable bullet-point strings; phrase as truthful suggestions, not fabricated achievements), resume_summary (one sentence). Resume:\n{resume[:18000]}\n\nJob description:\n{job[:12000]}'''
    try:
        if provider == 'gemini' and os.getenv('GEMINI_API_KEY'):
            import google.generativeai as genai
            genai.configure(api_key=os.getenv('GEMINI_API_KEY'))
            model = genai.GenerativeModel('gemini-1.5-flash', generation_config={'response_mime_type': 'application/json', 'temperature': 0.2})
            response = model.generate_content(prompt)
            raw = response.text
        elif provider == 'openai' and os.getenv('OPENAI_API_KEY'):
            from openai import OpenAI
            client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))
            response = client.chat.completions.create(model='gpt-4o-mini', response_format={'type':'json_object'}, temperature=0.2, messages=[{'role':'system','content':'Return accurate resume matching analysis as JSON only.'},{'role':'user','content':prompt}])
            raw = response.choices[0].message.content
        else:
            return None
        result = json.loads(raw)
        result['match_score'] = max(0, min(100, int(result.get('match_score', 0))))
        result['keyword_score'] = max(0, min(100, int(result.get('keyword_score', result['match_score']))))
        for key in ('matched_skills','missing_skills','improvements'):
            if not isinstance(result.get(key), list): result[key] = []
        return result
    except Exception as exc:
        print(f'LLM analysis unavailable; using fallback: {exc}')
        return None


def store_embedding(resume: str, job: str, score: int):
    """Store an optional semantic record when PostgreSQL, pgvector and OpenAI are configured."""
    if not os.getenv('DATABASE_URL') or not os.getenv('OPENAI_API_KEY'):
        return
    try:
        from sqlalchemy import create_engine, text
        from openai import OpenAI
        from pgvector.sqlalchemy import Vector
        engine = create_engine(os.getenv('DATABASE_URL'))
        with engine.begin() as conn:
            conn.execute(text('CREATE EXTENSION IF NOT EXISTS vector'))
            conn.execute(text('''CREATE TABLE IF NOT EXISTS match_embeddings (
                id BIGSERIAL PRIMARY KEY,
                resume_excerpt TEXT NOT NULL,
                job_excerpt TEXT NOT NULL,
                match_score INTEGER NOT NULL,
                embedding vector(1536),
                created_at TIMESTAMPTZ DEFAULT NOW()
            )'''))
            excerpt = f'Resume: {resume[:3000]}\nJob: {job[:3000]}'
            embedding = OpenAI().embeddings.create(model='text-embedding-3-small', input=excerpt).data[0].embedding
            conn.execute(text('INSERT INTO match_embeddings (resume_excerpt, job_excerpt, match_score, embedding) VALUES (:r,:j,:s,CAST(:e AS vector))'), {'r':resume[:3000], 'j':job[:3000], 's':score, 'e':str(embedding)})
    except Exception as exc:
        print(f'Optional pgvector storage skipped: {exc}')


class JobCreate(BaseModel):
    title: str
    company: str
    location: str
    type: str = 'Full-time'
    salary: str = ''
    description: str
    requirements: list[str] = Field(default_factory=list)

class RegisterRequest(BaseModel):
    name: str
    email: str
    password: str
    role: str
    company: str = ''

class LoginRequest(BaseModel):
    email: str
    password: str

class ProfileUpdate(BaseModel):
    name: str
    company: str = ''

JOBS = [
    {'id':'job-1','title':'Frontend Developer','company':'Northstar Labs','location':'Cape Town, South Africa','type':'Full-time','salary':'R35k – R48k','description':'Build polished, accessible product experiences with React and modern frontend tooling.','requirements':['React','JavaScript','TypeScript','CSS'], 'posted':'2 days ago'},
    {'id':'job-2','title':'Product Designer','company':'Kinetic Studio','location':'Johannesburg, South Africa','type':'Hybrid','salary':'R30k – R42k','description':'Shape end-to-end product journeys across research, wireframes and high-fidelity interfaces.','requirements':['Figma','User research','Prototyping','Design systems'], 'posted':'Today'},
    {'id':'job-3','title':'Junior Python Developer','company':'DataBridge','location':'Remote','type':'Remote','salary':'R25k – R35k','description':'Develop APIs, automate workflows and contribute to data-driven applications.','requirements':['Python','FastAPI','SQL','REST APIs'], 'posted':'3 days ago'},
    {'id':'job-4','title':'Full Stack Software Engineer','company':'Brightside Digital','location':'Cape Town, South Africa','type':'Hybrid','salary':'R42k – R58k','description':'Deliver customer-facing features across a React frontend and Python services, collaborating with product and design from discovery through release.','requirements':['React','TypeScript','Python','REST APIs','PostgreSQL'], 'posted':'Today'},
    {'id':'job-5','title':'Data Analyst','company':'InsightWorks','location':'Johannesburg, South Africa','type':'Full-time','salary':'R28k – R40k','description':'Turn business questions into reliable reports and clear insights that help teams make informed decisions.','requirements':['SQL','Excel','Power BI','Data visualization'], 'posted':'1 day ago'},
    {'id':'job-6','title':'Digital Marketing Coordinator','company':'Goodkind Retail','location':'Durban, South Africa','type':'Hybrid','salary':'R22k – R30k','description':'Coordinate digital campaigns, maintain the content calendar and report on channel performance across a growing retail brand.','requirements':['Digital marketing','Google Analytics','Content writing','Social media'], 'posted':'2 days ago'},
    {'id':'job-7','title':'Customer Support Specialist','company':'CloudDesk','location':'Remote','type':'Remote','salary':'R18k – R25k','description':'Help customers get the most from a cloud software product through thoughtful, timely support across email and live chat.','requirements':['Customer service','Communication','Problem solving','CRM'], 'posted':'Today'},
    {'id':'job-8','title':'UX Researcher','company':'Kinetic Studio','location':'Johannesburg, South Africa','type':'Hybrid','salary':'R32k – R45k','description':'Plan and run interviews, usability studies and synthesis workshops to bring customer evidence into product decisions.','requirements':['User research','Usability testing','Interviewing','Figma'], 'posted':'3 days ago'},
    {'id':'job-9','title':'DevOps Engineer','company':'Northstar Labs','location':'Remote','type':'Remote','salary':'R45k – R62k','description':'Improve the reliability and delivery speed of production services by building maintainable cloud infrastructure and deployment workflows.','requirements':['AWS','Docker','CI/CD','Linux','Terraform'], 'posted':'1 day ago'},
    {'id':'job-10','title':'Human Resources Administrator','company':'PeopleFirst Group','location':'Pretoria, South Africa','type':'Full-time','salary':'R20k – R28k','description':'Support the employee lifecycle by coordinating recruitment administration, onboarding, records and day-to-day HR queries.','requirements':['Human resources','Administration','Recruitment','Communication'], 'posted':'4 days ago'},
    {'id':'job-11','title':'Finance Assistant','company':'Evergreen Advisory','location':'Cape Town, South Africa','type':'Full-time','salary':'R23k – R32k','description':'Assist the finance team with reconciliations, invoice processing and accurate monthly reporting in a collaborative environment.','requirements':['Bookkeeping','Excel','Reconciliation','Attention to detail'], 'posted':'2 days ago'},
    {'id':'job-12','title':'Business Development Representative','company':'CloudDesk','location':'Johannesburg, South Africa','type':'Hybrid','salary':'R24k – R34k','description':'Build relationships with prospective customers, understand their needs and create qualified opportunities for the sales team.','requirements':['Sales','Lead generation','Communication','CRM'], 'posted':'Today'},
    {'id':'job-13','title':'Content Writer','company':'Goodkind Retail','location':'Remote','type':'Remote','salary':'R20k – R29k','description':'Create useful, on-brand copy for web pages, campaigns and product launches, working closely with marketing and design.','requirements':['Copywriting','Editing','SEO','Content strategy'], 'posted':'5 days ago'},
]
APPLICATIONS = []
USERS = {}
SESSIONS = {}

def create_password_hash(password: str, salt: Optional[bytes] = None) -> tuple[str, str]:
    salt = salt or secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac('sha256', password.encode(), salt, 310_000)
    return salt.hex(), digest.hex()

def get_current_user(authorization: Optional[str] = Header(default=None)):
    if not authorization or not authorization.startswith('Bearer '):
        raise HTTPException(status_code=401, detail='Please sign in to continue.')
    email = SESSIONS.get(authorization[7:])
    user = USERS.get(email) if email else None
    if not user:
        raise HTTPException(status_code=401, detail='Your session has expired. Please sign in again.')
    return user

def require_role(role: str):
    def role_guard(user: dict = Depends(get_current_user)):
        if user['role'] != role:
            raise HTTPException(status_code=403, detail=f'A {role} account is required for this action.')
        return user
    return role_guard

def public_user(user: dict) -> dict:
    return {key: user[key] for key in ('id', 'name', 'email', 'role', 'company')}

def issue_session(user: dict) -> dict:
    token = secrets.token_urlsafe(32)
    SESSIONS[token] = user['email']
    return {'access_token': token, 'token_type': 'bearer', 'user': public_user(user)}

@asynccontextmanager
async def lifespan(app: FastAPI):
    yield

app = FastAPI(title='Matchly Resume Matcher API', version='1.0.0', lifespan=lifespan)
origins = [x.strip() for x in os.getenv('FRONTEND_ORIGINS', 'http://localhost:5173').split(',')]
app.add_middleware(CORSMiddleware, allow_origins=origins, allow_credentials=True, allow_methods=['*'], allow_headers=['*'])

@app.get('/api/health')
def health():
    return {'status':'ok', 'service':'Matchly Job Portal API'}

@app.post('/api/auth/register')
def register_account(payload: RegisterRequest):
    name = payload.name.strip()
    email = payload.email.strip().lower()
    role = payload.role.strip().lower()
    company = payload.company.strip()
    if len(name) < 2 or '@' not in email or '.' not in email.rsplit('@', 1)[-1]:
        raise HTTPException(status_code=400, detail='Enter a valid name and email address.')
    if len(payload.password) < 8:
        raise HTTPException(status_code=400, detail='Password must be at least 8 characters long.')
    if role not in ('candidate', 'employer'):
        raise HTTPException(status_code=400, detail='Choose a candidate or employer account.')
    if role == 'employer' and len(company) < 2:
        raise HTTPException(status_code=400, detail='Enter your company name to create an employer account.')
    if email in USERS:
        raise HTTPException(status_code=409, detail='An account with this email already exists. Please sign in.')
    salt, password_hash = create_password_hash(payload.password)
    user = {'id':str(uuid.uuid4()), 'name':name, 'email':email, 'role':role, 'company':company, 'salt':salt, 'password_hash':password_hash}
    USERS[email] = user
    return issue_session(user)

@app.post('/api/auth/login')
def login_account(payload: LoginRequest):
    email = payload.email.strip().lower()
    user = USERS.get(email)
    if not user:
        raise HTTPException(status_code=401, detail='Email or password is incorrect.')
    salt, password_hash = create_password_hash(payload.password, bytes.fromhex(user['salt']))
    if not hmac.compare_digest(password_hash, user['password_hash']):
        raise HTTPException(status_code=401, detail='Email or password is incorrect.')
    return issue_session(user)

@app.get('/api/auth/me')
def current_account(user: dict = Depends(get_current_user)):
    return public_user(user)

@app.patch('/api/auth/profile')
def update_profile(payload: ProfileUpdate, user: dict = Depends(get_current_user)):
    name = payload.name.strip()
    company = payload.company.strip()
    if len(name) < 2:
        raise HTTPException(status_code=400, detail='Name must be at least 2 characters long.')
    if user['role'] == 'employer' and len(company) < 2:
        raise HTTPException(status_code=400, detail='Company name must be at least 2 characters long.')
    old_company = user['company']
    user['name'] = name
    if user['role'] == 'employer':
        user['company'] = company
        if company != old_company:
            employer_job_ids = {job['id'] for job in JOBS if job.get('owner_id') == user['id']}
            for job in JOBS:
                if job['id'] in employer_job_ids:
                    job['company'] = company
            for application in APPLICATIONS:
                if application['job_id'] in employer_job_ids:
                    application['company'] = company
    return public_user(user)

@app.post('/api/auth/logout')
def logout_account(authorization: Optional[str] = Header(default=None)):
    if authorization and authorization.startswith('Bearer '):
        SESSIONS.pop(authorization[7:], None)
    return {'status':'ok'}

@app.get('/api/jobs')
def list_jobs():
    return JOBS

@app.post('/api/jobs')
def create_job(job: JobCreate, user: dict = Depends(require_role('employer'))):
    if len(job.title.strip()) < 3 or len(job.description.strip()) < 20:
        raise HTTPException(status_code=400, detail='Please provide a job title and complete description.')
    record = job.model_dump()
    record.update({'id':str(uuid.uuid4()), 'posted':'Just now', 'owner_id':user['id'], 'company':user['company']})
    JOBS.insert(0, record)
    return record

@app.post('/api/jobs/{job_id}/apply')
async def apply_job(job_id: str, cover_letter: str = Form(''), resume: Optional[UploadFile] = File(None), user: dict = Depends(require_role('candidate'))):
    job = next((item for item in JOBS if item['id'] == job_id), None)
    if not job:
        raise HTTPException(status_code=404, detail='Job not found.')
    if resume and resume.filename:
        if resume.content_type not in ('application/pdf', 'application/octet-stream') and not resume.filename.lower().endswith('.pdf'):
            raise HTTPException(status_code=400, detail='Please upload a PDF resume.')
        if len(await resume.read()) > 10 * 1024 * 1024:
            raise HTTPException(status_code=413, detail='Resume must be smaller than 10 MB.')
    application = {
        'id':str(uuid.uuid4()), 'job_id':job_id, 'job_title':job['title'], 'company':job['company'],
        'name':user['name'], 'email':user['email'], 'applicant_id':user['id'], 'cover_letter':cover_letter.strip(),
        'resume_filename':resume.filename if resume else None,
        'status':'Submitted', 'submitted_at':datetime.now(timezone.utc).isoformat()
    }
    APPLICATIONS.insert(0, application)
    return application

@app.get('/api/applications')
def list_applications(user: dict = Depends(get_current_user)):
    if user['role'] == 'candidate':
        return [application for application in APPLICATIONS if application['applicant_id'] == user['id']]
    employer_job_ids = {job['id'] for job in JOBS if job.get('owner_id') == user['id']}
    return [application for application in APPLICATIONS if application['job_id'] in employer_job_ids]

@app.post('/api/analyze')
async def analyze(resume: UploadFile = File(...), job_description: str = Form(...)):
    if resume.content_type not in ('application/pdf', 'application/octet-stream') and not (resume.filename or '').lower().endswith('.pdf'):
        raise HTTPException(status_code=400, detail='Please upload a PDF file.')
    if not job_description or len(job_description.strip()) < 40:
        raise HTTPException(status_code=400, detail='Please provide a complete job description (at least 40 characters).')
    data = await resume.read()
    if len(data) > 10 * 1024 * 1024:
        raise HTTPException(status_code=413, detail='PDF must be smaller than 10 MB.')
    try:
        resume_text = extract_pdf(data)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    result = llm_analysis(resume_text, job_description.strip()) or fallback_analysis(resume_text, job_description.strip())
    store_embedding(resume_text, job_description.strip(), result['match_score'])
    result['filename'] = resume.filename or 'resume.pdf'
    result['analysis_mode'] = 'AI' if os.getenv('OPENAI_API_KEY') or os.getenv('GEMINI_API_KEY') else 'keyword-fallback'
    return result
