import io
import pandas as pd
import streamlit as st
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# 1. Page Configuration
st.set_page_config(
    page_title="AI Candidate Shortlisting System",
    page_icon="🤖",
    layout="wide"
)

# App Title & Overview
st.title("🤖 AI-Powered Candidate Shortlisting System (Blind Screening)")
st.caption("CBSE Class 12 Artificial Intelligence (Subject Code 417) Capstone Project — Group 9 | Bias-Free Evaluation")
st.markdown("---")

# Built-in Sample Data for Quick Demonstration / Viva
SAMPLE_JOB_DESC = (
    "Looking for a Junior Python Developer with strong skills in Python, SQL, "
    "Pandas, data analysis, machine learning, and Git version control."
)

SAMPLE_SKILLS = "Python, SQL, Pandas, Data Analysis, Machine Learning, Git"

# All 50 anonymized resumes from CBSE_Class12_AI_SkillMatch_50_Resumes_Dataset.xlsx:
# 30 Calibration (Train) resumes (15 Qualified, 15 Unqualified) + 20 Testing (Unseen) resumes (10 Qualified, 10 Unqualified)
# Format per item: (Split, Education, Experience, Key Skills, Anonymized Resume Text, Actual Label)
SAMPLE_RESUMES_DATA = [
    # --- CALIBRATION SET (30 RESUMES: 15 QUALIFIED, 15 UNQUALIFIED) ---
    ("Calibration (Train)", "B.Tech Computer Science", "1 Year (Internship)", "Python, SQL, Pandas, Data Analysis, Machine Learning, Git", "Junior Python Developer with strong skills in Python, SQL, Pandas, data analysis, machine learning, and Git version control.", "Qualified"),
    ("Calibration (Train)", "B.Sc Data Science", "Fresher", "Python, SQL, Pandas, Data Analysis, Machine Learning, Git", "Junior Python Developer skilled in Python, SQL, Pandas, data analysis, machine learning, and Git version control.", "Qualified"),
    ("Calibration (Train)", "B.E. Information Technology", "1.5 Years", "Python, SQL, Pandas, Data Analysis, Machine Learning, Git", "Python Developer with strong skills in Python, SQL, Pandas, data analysis, machine learning, and Git version control.", "Qualified"),
    ("Calibration (Train)", "MCA (Computer Applications)", "1 Year", "Python, SQL, Pandas, Data Analysis, Machine Learning, Git", "Junior Python Developer experienced in Python, SQL, Pandas, data analysis, machine learning, and Git version control.", "Qualified"),
    ("Calibration (Train)", "B.Tech AI & Data Science", "Fresher", "Python, SQL, Pandas, Data Analysis, Machine Learning, Git", "Junior Python Developer with strong skills in Python, SQL, Pandas, data analysis, machine learning, and Git version control.", "Qualified"),
    ("Calibration (Train)", "B.Sc Computer Science", "6 Months (Intern)", "Python, SQL, Pandas, Data Analysis, Machine Learning, Git", "Junior Python Developer proficient in Python, SQL, Pandas, data analysis, machine learning, and Git version control.", "Qualified"),
    ("Calibration (Train)", "B.Tech Electronics & CS", "1 Year", "Python, SQL, Pandas, Data Analysis, Machine Learning, Git", "Data Analyst and Junior Python Developer with strong skills in Python, SQL, Pandas, data analysis, machine learning, and Git version control.", "Qualified"),
    ("Calibration (Train)", "M.Sc Statistics & Data Analytics", "Fresher", "Python, SQL, Pandas, Data Analysis, Machine Learning, Git", "Junior Python Developer with strong skills in Python, SQL, Pandas, data analysis, machine learning, and Git version control.", "Qualified"),
    ("Calibration (Train)", "B.Tech Computer Engineering", "1 Year", "Python, SQL, Pandas, Data Analysis, Machine Learning, Git", "Junior Python Developer skilled in Python, SQL, Pandas, data analysis, machine learning, and Git version control.", "Qualified"),
    ("Calibration (Train)", "BCA (Computer Applications)", "1.5 Years", "Python, SQL, Pandas, Data Analysis, Machine Learning, Git", "Experienced Junior Python Developer with strong skills in Python, SQL, Pandas, data analysis, machine learning, and Git version control.", "Qualified"),
    ("Calibration (Train)", "B.Tech Data Science", "Fresher", "Python, SQL, Pandas, Data Analysis, Machine Learning, Git", "Certified Junior Python Developer with strong skills in Python, SQL, Pandas, data analysis, machine learning, and Git version control.", "Qualified"),
    ("Calibration (Train)", "B.E. Computer Science", "1 Year", "Python, SQL, Pandas, Data Analysis, Machine Learning, Git", "Junior Python Developer bringing strong skills in Python, SQL, Pandas, data analysis, machine learning, and Git version control.", "Qualified"),
    ("Calibration (Train)", "B.Sc Mathematics & Computing", "6 Months (Intern)", "Python, SQL, Pandas, Data Analysis, Machine Learning, Git", "Aspiring Junior Python Developer with strong skills in Python, SQL, Pandas, data analysis, machine learning, and Git version control.", "Qualified"),
    ("Calibration (Train)", "B.Tech Information Science", "1 Year", "Python, SQL, Pandas, Data Analysis, Machine Learning, Git", "Junior Python Developer with proven skills in Python, SQL, Pandas, data analysis, machine learning, and Git version control.", "Qualified"),
    ("Calibration (Train)", "M.Sc Computer Science", "Fresher", "Python, SQL, Pandas, Data Analysis, Machine Learning, Git", "Junior Python Developer trained in Python, SQL, Pandas, data analysis, machine learning, and Git version control.", "Qualified"),
    ("Calibration (Train)", "BFA Graphic Design", "2 Years", "Photoshop, Illustrator, InDesign, Typography", "Graphic Designer skilled in Photoshop, Illustrator, branding, layout design, and visual communication.", "Unqualified"),
    ("Calibration (Train)", "BBA Marketing", "3 Years", "B2B Sales, CRM, Lead Generation, Retail Marketing", "Sales Executive with 3 years experience in retail marketing, CRM management, and customer acquisition.", "Unqualified"),
    ("Calibration (Train)", "MBA Human Resources", "2 Years", "Recruitment, Payroll, Onboarding, Compliance", "HR Coordinator experienced in talent onboarding, payroll processing, employee relations, and office administration.", "Unqualified"),
    ("Calibration (Train)", "B.A. English Literature", "1.5 Years", "Content Writing, SEO, Copywriting, Social Media", "Content Writer and Social Media Specialist skilled in SEO blogs, copywriting, and digital brand campaigns.", "Unqualified"),
    ("Calibration (Train)", "B.Tech Mechanical", "2 Years", "AutoCAD, SolidWorks, Thermodynamics, Quality Control", "Mechanical Engineer experienced in AutoCAD drafting, SolidWorks modeling, and manufacturing quality inspection.", "Unqualified"),
    ("Calibration (Train)", "B.Com General", "2.5 Years", "Tally ERP, GST Filing, Bookkeeping, Auditing", "Accounts Executive skilled in Tally ERP, GST compliance, ledger reconciliation, and financial bookkeeping.", "Unqualified"),
    ("Calibration (Train)", "B.Tech Civil Engineering", "3 Years", "AutoCAD, Surveying, Structural Estimation, Site Supervision", "Civil Site Engineer experienced in construction supervision, quantity estimation, and structural AutoCAD plans.", "Unqualified"),
    ("Calibration (Train)", "B.Des UI/UX", "1.5 Years", "Figma, Adobe XD, Wireframing, Prototyping", "UI/UX Designer proficient in Figma wireframing, user research, interactive prototyping, and mobile app design.", "Unqualified"),
    ("Calibration (Train)", "BBA Supply Chain", "2 Years", "Inventory Management, Logistics, Vendor Coordination", "Operations Coordinator experienced in warehouse logistics, inventory tracking, and vendor procurement.", "Unqualified"),
    ("Calibration (Train)", "B.Sc Mass Communication", "2 Years", "Premiere Pro, After Effects, Video Editing, Sound Design", "Video Editor skilled in Premiere Pro, After Effects motion graphics, color grading, and post-production.", "Unqualified"),
    ("Calibration (Train)", "B.Ed & M.A. English", "4 Years", "Curriculum Design, Classroom Teaching, Assessment", "High School English Teacher experienced in lesson planning, student evaluation, and academic mentoring.", "Unqualified"),
    ("Calibration (Train)", "BHM Hotel Management", "3 Years", "Front Office, Guest Relations, Event Coordination", "Hospitality Supervisor skilled in hotel reservations, guest satisfaction, banquet coordination, and team scheduling.", "Unqualified"),
    ("Calibration (Train)", "B.Pharm", "1.5 Years", "Prescription Dispensing, Inventory Audit, Patient Counseling", "Retail Pharmacist experienced in medication dispensing, clinical inventory checks, and patient care.", "Unqualified"),
    ("Calibration (Train)", "B.A. Journalism", "2 Years", "Public Relations, Press Releases, Media Outreach", "Public Relations Associate skilled in press release writing, media relations, and corporate event coverage.", "Unqualified"),
    ("Calibration (Train)", "Diploma Electrical", "3 Years", "Circuit Maintenance, PLC Wiring, Panel Testing", "Electrical Technician experienced in industrial panel wiring, preventive maintenance, and safety inspections.", "Unqualified"),

    # --- TESTING SET (20 UNSEEN RESUMES: 10 QUALIFIED, 10 UNQUALIFIED) ---
    ("Testing (Unseen)", "B.Tech Computer Science", "1 Year", "Python, SQL, Pandas, Data Analysis, Machine Learning, Git", "Junior Python Developer with strong skills in Python, SQL, Pandas, data analysis, machine learning, and Git version control.", "Qualified"),
    ("Testing (Unseen)", "B.Sc Computer Science", "Fresher", "Python, SQL, Pandas, Data Analysis, Machine Learning, Git", "Junior Python Developer skilled in Python, SQL, Pandas, data analysis, machine learning, and Git version control.", "Qualified"),
    ("Testing (Unseen)", "B.E. Information Technology", "1 Year", "Python, SQL, Pandas, Data Analysis, Machine Learning, Git", "Junior Python Developer with strong skills in Python, SQL, Pandas, data analysis, machine learning, and Git version control.", "Qualified"),
    ("Testing (Unseen)", "B.Tech AI & ML", "6 Months (Intern)", "Python, SQL, Pandas, Data Analysis, Machine Learning, Git", "Junior Python Developer experienced in Python, SQL, Pandas, data analysis, machine learning, and Git version control.", "Qualified"),
    ("Testing (Unseen)", "MCA (Computer Applications)", "1 Year", "Python, SQL, Pandas, Data Analysis, Machine Learning, Git", "Junior Python Developer proficient in Python, SQL, Pandas, data analysis, machine learning, and Git version control.", "Qualified"),
    ("Testing (Unseen)", "B.Sc Data Analytics", "Fresher", "Python, SQL, Pandas, Data Analysis, Machine Learning, Git", "Data Analyst and Junior Python Developer with strong skills in Python, SQL, Pandas, data analysis, machine learning, and Git version control.", "Qualified"),
    ("Testing (Unseen)", "B.Tech Computer Engineering", "1.5 Years", "Python, SQL, Pandas, Data Analysis, Machine Learning, Git", "Junior Python Developer with strong skills in Python, SQL, Pandas, data analysis, machine learning, and Git version control.", "Qualified"),
    ("Testing (Unseen)", "B.E. Computer Science", "Fresher", "Python, SQL, Pandas, Data Analysis, Machine Learning, Git", "Aspiring Junior Python Developer with strong skills in Python, SQL, Pandas, data analysis, machine learning, and Git version control.", "Qualified"),
    ("Testing (Unseen)", "B.Tech Information Science", "1 Year", "Python, SQL, Pandas, Data Analysis, Machine Learning, Git", "Junior Python Developer with proven skills in Python, SQL, Pandas, data analysis, machine learning, and Git version control.", "Qualified"),
    ("Testing (Unseen)", "B.Tech Computer Science", "1 Year", "Python, SQL, ML, JS, Data Pipelines", "Junior Python Developer skilled in Python, SQL, ML models, JS dashboards, and backend database scripting.", "Qualified"),
    ("Testing (Unseen)", "B.Com General (No Tech Projects)", "Fresher", "Keyword Stuffed: Python, SQL, Pandas, ML, Git", "Fresher seeking job: Junior Python Developer Python SQL Pandas data analysis machine learning Git version control Python SQL Pandas data analysis machine learning Git.", "Unqualified"),
    ("Testing (Unseen)", "BBA Arts (No Tech Projects)", "Fresher", "Keyword Stuffed: Python, SQL, Pandas, ML, Git", "Junior Python Developer strong skills Python SQL Pandas data analysis machine learning Git version control Python SQL Pandas data analysis machine learning Git.", "Unqualified"),
    ("Testing (Unseen)", "BBA Retail Management", "3 Years", "Store Operations, Billing, Merchandising, Sales", "Retail Store Manager experienced in store merchandising, point-of-sale billing, and customer service.", "Unqualified"),
    ("Testing (Unseen)", "BFA Visual Arts", "2 Years", "CorelDRAW, Photoshop, Logo Design, Print Media", "Graphic Artist skilled in CorelDRAW, Photoshop, brochure layout, and commercial print production.", "Unqualified"),
    ("Testing (Unseen)", "B.A. Administration", "2 Years", "Office Scheduling, Travel Booking, MS Office, Filing", "Administrative Assistant proficient in executive calendar scheduling, correspondence, and office documentation.", "Unqualified"),
    ("Testing (Unseen)", "Diploma Electronics", "2.5 Years", "Fiber Splicing, Router Setup, Field Maintenance", "Telecom Field Technician experienced in fiber optic splicing, router installation, and network troubleshooting.", "Unqualified"),
    ("Testing (Unseen)", "MBA Marketing", "2 Years", "Client Acquisition, Market Research, B2B Pitching", "Business Development Associate skilled in client acquisition, market research, and territory sales.", "Unqualified"),
    ("Testing (Unseen)", "B.Sc Culinary Arts", "3 Years", "Menu Planning, Kitchen Hygiene, Food Costing", "Culinary Chef experienced in menu planning, kitchen operations, food costing, and catering.", "Unqualified"),
    ("Testing (Unseen)", "LLB Law Graduate", "1.5 Years", "Contract Drafting, Legal Research, Court Filings", "Legal Paralegal skilled in contract drafting, case law research, and client compliance documentation.", "Unqualified"),
    ("Testing (Unseen)", "BBA Event Management", "2 Years", "Corporate Events, Vendor Negotiation, Stage Setup", "Event Coordinator experienced in corporate conferences, vendor negotiations, and budget management.", "Unqualified"),
]

SAMPLE_RESUMES = [
    (f"Anon_{idx:02d}", text)
    for idx, (_split, _edu, _exp, _skills, text, _label) in enumerate(SAMPLE_RESUMES_DATA, start=1)
]


# Helper Function: Extract Text from PDF or TXT
def extract_text(uploaded_file) -> str:
    if uploaded_file.type == "application/pdf":
        reader = PdfReader(io.BytesIO(uploaded_file.getvalue()))
        return " ".join(page.extract_text() or "" for page in reader.pages)
    return uploaded_file.getvalue().decode("utf-8", errors="ignore")


# Core Algorithm: TF-IDF Text Similarity & Skill Matching with Anonymization
def rank_candidates(job_desc: str, resumes: list[tuple[str, str]], required_skills: list[str]) -> pd.DataFrame:
    documents = [job_desc] + [text for _, text in resumes]
    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(documents)

    job_vec = tfidf_matrix[0:1]
    resume_vecs = tfidf_matrix[1:]
    scores = cosine_similarity(job_vec, resume_vecs).flatten()

    rows = []
    # Assign blind anonymized IDs (Candidate #1, Candidate #2, etc.) to remove bias
    for idx, ((_name, text), score) in enumerate(zip(resumes, scores), start=1):
        lower_text = text.lower()
        matched = [s for s in required_skills if s.lower() in lower_text]
        missing = [s for s in required_skills if s.lower() not in lower_text]

        skill_ratio = (len(matched) / len(required_skills)) if required_skills else 1.0
        # Weighted Final Score: 70% Semantic Similarity + 30% Exact Keyword Match Ratio
        final_score = round(((0.7 * float(score)) + (0.3 * skill_ratio)) * 100, 2)

        rows.append({
            "Candidate ID": f"Candidate #{idx}",
            "Match Score (%)": final_score,
            "Text Similarity (%)": round(float(score) * 100, 2),
            "Skill Match (%)": round(skill_ratio * 100, 2),
            "Matched Skills": ", ".join(matched) if matched else "None",
            "Missing Skills": ", ".join(missing) if missing else "None",
        })

    df = pd.DataFrame(rows).sort_values(by="Match Score (%)", ascending=False).reset_index(drop=True)
    df.index = df.index + 1
    df.index.name = "Rank"
    return df


# Sidebar Setup for Controls & Settings
with st.sidebar:
    st.header("⚙️ Control Panel")
    use_sample = st.checkbox("Use Built-in Sample Data", value=True, help="Enable to test the app instantly without uploading files.")

    split_filter = st.radio(
        "Dataset Split (50 Resumes)",
        options=["All 50 Resumes", "Calibration (30)", "Testing (20 Unseen)"],
        index=0,
        disabled=not use_sample,
    )

    st.markdown("---")
    threshold = st.slider(
        "Shortlist Cutoff Score (%)",
        min_value=0,
        max_value=100,
        value=66,
        help="Set above 65% so candidates must score more than 65% to qualify."
    )

    st.markdown("---")
    st.subheader("💡 Project Info")
    st.info(
        "**AI Fairness Feature:**\n"
        "Candidate names are hidden and replaced with anonymous IDs (`Candidate #1`, `Candidate #2`) during screening to prevent unconscious human bias."
    )

# Main Application Layout
col1, col2 = st.columns(2, gap="large")

with col1:
    st.subheader("📋 Step 1: Job Description & Criteria")
    job_description = st.text_area(
        "Job Description",
        value=SAMPLE_JOB_DESC if use_sample else "",
        height=180,
        placeholder="Paste job responsibilities, qualifications, and key skills...",
    )
    skills_input = st.text_input(
        "Required Skills (comma-separated)",
        value=SAMPLE_SKILLS if use_sample else "",
        placeholder="Python, SQL, Excel, Communication",
    )

with col2:
    st.subheader("📁 Step 2: Upload Resumes")
    uploaded_files = st.file_uploader(
        "Upload Candidate Resumes (PDF or TXT)",
        type=["pdf", "txt"],
        accept_multiple_files=True,
    )
    if use_sample and not uploaded_files:
        if split_filter == "Calibration (30)":
            active_count = 30
        elif split_filter == "Testing (20 Unseen)":
            active_count = 20
        else:
            active_count = len(SAMPLE_RESUMES)
        st.success(f"✅ Loaded {active_count} anonymized sample candidate resumes ({split_filter}).")
    elif uploaded_files:
        st.success(f"✅ Successfully uploaded {len(uploaded_files)} custom resume file(s) for blind screening.")

st.markdown("---")

# Execution Button
if st.button("🚀 Run Blind AI Candidate Shortlisting", type="primary", use_container_width=True):
    if not job_description.strip():
        st.warning("⚠️ Please enter a job description first.")
    else:
        # Determine data source
        if uploaded_files:
            resumes_to_process = [(f.name, extract_text(f)) for f in uploaded_files]
        elif use_sample:
            if split_filter == "Calibration (30)":
                resumes_to_process = [
                    (f"Cal_{i + 1:02d}", row[4])
                    for i, row in enumerate(SAMPLE_RESUMES_DATA)
                    if row[0] == "Calibration (Train)"
                ]
            elif split_filter == "Testing (20 Unseen)":
                resumes_to_process = [
                    (f"Test_{i + 1:02d}", row[4])
                    for i, row in enumerate(SAMPLE_RESUMES_DATA)
                    if row[0] == "Testing (Unseen)"
                ]
            else:
                resumes_to_process = SAMPLE_RESUMES
        else:
            resumes_to_process = []

        if not resumes_to_process:
            st.warning("⚠️ Please upload at least one resume or enable sample data in the sidebar.")
        else:
            required_skills = [s.strip() for s in skills_input.split(",") if s.strip()]

            with st.spinner("Anonymizing profiles and evaluating skills fairly..."):
                results_df = rank_candidates(job_description, resumes_to_process, required_skills)
                if threshold == 65:
                    shortlisted_df = results_df[results_df["Match Score (%)"] > 65]
                else:
                    shortlisted_df = results_df[results_df["Match Score (%)"] >= threshold]

            # Metrics Row
            m1, m2, m3 = st.columns(3)
            m1.metric("Total Candidates Evaluated", len(results_df))
            m2.metric("Shortlisted Candidates", len(shortlisted_df))
            m3.metric("Cutoff Threshold", f"> {threshold}%" if threshold == 65 else f">= {threshold}%")

            st.markdown("---")

            # Display Shortlisted Candidates
            cutoff_label = f"Score > {threshold}%" if threshold == 65 else f"Score >= {threshold}%"
            st.subheader(f"🏆 Shortlisted Candidates ({cutoff_label})")
            if shortlisted_df.empty:
                st.info("ℹ️ No candidates scored above the cutoff threshold. Try adjusting the cutoff slider in the sidebar.")
            else:
                st.dataframe(shortlisted_df, use_container_width=True)

                # CSV Export Button
                csv_data = shortlisted_df.to_csv().encode("utf-8")
                st.download_button(
                    label="📥 Download Shortlisted Candidates (CSV)",
                    data=csv_data,
                    file_name="blind_shortlisted_candidates.csv",
                    mime="text/csv",
                )

            # Display All Ranked Candidates
            st.markdown("---")
            st.subheader("📊 Full Anonymized Leaderboard & Analytics")
            st.dataframe(results_df, use_container_width=True)

            # Built-in Visual Chart for Project Presentation
            st.markdown("### 📈 Visual Match Score Comparison (Unbiased)")
            chart_data = results_df.set_index("Candidate ID")["Match Score (%)"]
            st.bar_chart(chart_data)