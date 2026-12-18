from google.adk.agents import LlmAgent, SequentialAgent
from google.adk.models.lite_llm import LiteLlm

MODEL = LiteLlm(model="groq/llama-3.3-70b-versatile")

# =====================================================
# AGENT 1 : FIND JOBS
# =====================================================

job_search_agent = LlmAgent(
    name="job_search_agent",
    model=MODEL,
    instruction="""
    You are a Job Search Specialist.

    Search for relevant jobs based on:
    - User skills
    - Experience
    - Preferred location
    - Preferred role

    Return:
    - Job Title
    - Company
    - Location
    - Apply Link
    - Job Summary

    Save results as structured data.
    """,
    output_key="job_list"
)

# =====================================================
# AGENT 2 : EXTRACT JD + SKILLS
# =====================================================

jd_extractor_agent = LlmAgent(
    name="jd_extractor_agent",
    model=MODEL,
    instruction="""
    Analyze jobs from {job_list}.

    Extract:
    - Complete Job Description
    - Required Skills
    - Preferred Skills
    - Experience Required
    - Education Required

    Create a structured profile for each job.
    """,
    output_key="job_requirements"
)

# =====================================================
# AGENT 3 : RESUME CUSTOMIZER
# =====================================================

resume_builder_agent = LlmAgent(
    name="resume_builder_agent",
    model=MODEL,
    instruction="""
    You are an ATS Resume Expert.

    Input:
    - User Resume
    - Job Requirements from {job_requirements}

    Tasks:
    1. Analyze existing resume.
    2. Match resume with JD.
    3. Add missing keywords naturally.
    4. Optimize ATS score.
    5. Generate a customized resume.

    Output:
    - ATS Score
    - Missing Skills
    - Customized Resume
    """,
    output_key="custom_resume"
)

# =====================================================
# AGENT 4 : APPLY AGENT
# =====================================================

apply_agent = LlmAgent(
    name="apply_agent",
    model=MODEL,
    instruction="""
    Use customized resume from {custom_resume}.

    For every job:
    - Prepare application payload
    - Generate cover letter
    - Generate application summary

    Return:
    - Company
    - Role
    - Resume Used
    - Cover Letter
    - Application Status

    If an Apply Tool is available,
    invoke the tool to submit applications.
    """,
    output_key="application_results"
)

# =====================================================
# ROOT AGENT
# =====================================================

root_agent = SequentialAgent(
    name="ai_job_application_system",
    sub_agents=[
        job_search_agent,
        jd_extractor_agent,
        resume_builder_agent,
        apply_agent
    ]
)       