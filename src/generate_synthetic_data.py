from load_initial_data import df
import os
from openai import OpenAI
import pandas as pd
import json
from validate_data import run_tests
from pathlib import Path
import tiktoken

client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))


def generate_synthetic_data(batch: int):
    csv_string = df.to_csv(index=False)
    prompt = f"""I would like you to generate synthetic data points given a dataset. I don't have enough data, and so you are going to create more. 
    The dataset contains profiles with the following columns: id, gender, city_residence, country_residence, countries_work 
    (countries where they have worked), age, preferred_language (speak language between french and english), tiles, area_of_expertise (area of expertise), research_method (the research method), description_your_description 
    (self description depend of the area of expertise and the titles), working_style (the working style), involved_in_global_health (involved in global health), global_health_challenge (global health challenge),
    platform_networking, roles (the role), role_names (depends on roles. Fill in if the role is to "be a mentor" or "be a mentor and be mentored", otherwise leave blank.), domain_mentorship_need (the domain in which they need mentorship), frequencies, durations,
    formats (depends on roles. Fill in if the role is to "be a mentor" or "be a mentor and be mentored", otherwise leave blank.), activities (depends on roles. Fill in if the role is to "be a mentor" or "be a mentor and be mentored", otherwise leave blank.). These responses can be in either English or French, 
    and some cells will not be filled. Your job is to generate synthetic data that mimics the complexity and the EXACT json structure of the following 
    entries. Each entry should be unique and realistic, maintaining logical consistency. As you are mimicing the given data, SOME OF YOUR RESPONSES 
    NEED TO BE IN FRENCH and some in English, and SOME FIELDS SHOULD BE LEFT COMPLETELY BLANK -- do this with the same rates that you see in the 
    examples! 'Lists' should be given as comma separated strings. For columns 'id',  only use numerical values, no characters AT ALL 
    (numbers or empty strings only). Please innovate and make creative entries for countries and professions, within reasonable context of given 
    jobs. ENTRIES MUST BE GENERATED IN JSON FORMAT!! {csv_string}"""

    prompt2 = f"""I would like you to generate synthetic data points given a dataset. I don't have enough data, and so you are going to create more. The dataset contains profiles with the following columns: id, gender, city_residence, country_residence(city of residence within country of residence), countries_work(countries where they have worked), 
    age, preferred_language (speak language between french and english), 
    tiles(The titles can be chosen from the following options: Student, Post-doctoral fellow, Academic/Professor, Researcher, Engineer, Health professional, Publisher, Biotech.If you choose Student, please select a level from the following options: High school, University, Master's, Doctorate.If you choose Academic/Professor, please select a level from the following options: Junior faculty/lecturer, Senior faculty/lecturer.
    If you choose Researcher, please select a level from the following options: Senior researcher, Junior researcher, Researcher assistant.If you choose Engineer, please select a level from the following options: Data Scientist, IT, Modeler, Statistics, Bioinformatics.If you choose Health professional, please select a level from the following options: Nurse, Doctor, Technician.Provide your answer in the form '[titles], [level]'),
    area_of_expertise (The area of expertise. This can be chosen from the following options:Epidemiology, Data Science, Dermatology, Infectious Diseases, Health Policy, Equity and Advocacy,Health Systems Strengthening,Global Health Diplomacy,Environmental Health,Laboratory medicine,Maternal and Child Health,Medicine,Non Communicable Diseases,Nutrition,Pathology,Pharmacy,Psychiatry/mental health,Public Health,Radiology,Substance use/addiction,Surgery,Technology/Computer Science.
    If you choose Data Science, please select a speciality from the following options: Statistics, Modelling, AI. If you choose Infectious Diseases, please select a speciality from the following options: HIV, TB, malaria.If you choose Laboratory medicine please select a speciality from the following options: Biology,Biochemistry,Genetics,Molecular Biology,Omics,Virology.
    If you choose Medicine, please select a speciality from the following options: Cardiology,Endocrinology,Gastroenterology,General,Oncology,Pulmonology.If you choose Technology/Computer Science, please select a speciality from the following options: Information Technology,HIS,Medical,Devices.Provide your answer in the form '[area of expertise], [specialty]'),
    research_method (The research methods. This can be choosen from the following options:Cost-effectiveness,Data science,Drug discovery,Ethics,Health services research,Implementation science,Observational cohorts,Quasi-experimental studies,Randomized trials.),
    description_your_self (Self description.This depends heavily on your area of expertise and specialty. generate a maximum 200-word description.), skills (skills are linked to the area of expertise), working_style (the working style), involved_in_global_health (involved in global health), global_health_challenge (global health challenge),
    reason_name (The reason name. This can be chosen from the following options: I'm seeking mentorship,I'm looking to provide mentorship, I'm seeking and looking to provide mentorship, I'm looking for collaborators,Identify collaborator(s), Provide training, Receive training, Finance projects.),
    role_name (The role depends on the reason name.  If the reason name is I'm looking to provide mentorship, I'm seeking and looking to provide mentorship, I'm looking for collaborators,Identify collaborator(s), Provide training, or "Finance projects", choose a role from the following options: Supervisor, Coach, Advisor, Sponsor, Teacher, Guide. if there is no reason name, leave the field blank.),
    frequencies(The frequency can be choosen from the folowing options: More than once a week, About once a week, A few times a month, Once a month,Less than once a month), 
    durations(The duration can be choosen from the following options:Short-term,Medium-term,Long-term.), formats (depends on role_name. The format can be choose from the following options: Full course, Short course, Tutoring, Small group. left blank if there is no role name), 
    activities (depends on role_name. The activity can be choosen from the following options: Write/finish a paper, Write/finish a grant, Discuss career development, Skill acquisition, Professional connections, General support. left blank if there is no role name). 
    organizations_work (names of organizations they have worked for), organizations_roles (their roles in these organizations),
    job_type(The job type can be full time or part time),years_current_job (years in their current job),number_connections.
    These responses can be in either English or French, and some cells will not be filled. 
    Your job is to generate synthetic data that mimics the complexity and the EXACT json structure of the following entries.Please trying to distribute the choices of area of expertise and reason name as evenly as possible between the different options.Make sure your choices are limited to the suggested options.Each entry should be unique and realistic, maintaining logical consistency. As you are mimicing the given data, SOME OF YOUR RESPONSES 
    NEED TO BE IN FRENCH and some in English, and SOME FIELDS SHOULD BE LEFT COMPLETELY BLANK -- do this with the same rates that you see in the examples! 'Lists' should be given as comma separated strings. For columns 'id', years_current_job, number_connections, only use numerical values, no characters AT ALL 
    (numbers or empty strings only). Please innovate and make creative entries for countries and professions, within reasonable context of given jobs. ENTRIES MUST BE GENERATED IN JSON FORMAT!! {csv_string}"""
    response = client.chat.completions.create(
        messages=[{"role": "user", "content": prompt2}],
        model="gpt-3.5-turbo-0125",
        n=128,
        temperature=0.8,
        response_format={"type": "json_object"},
    )
    encoding = tiktoken.encoding_for_model("gpt-3.5-turbo-0125")
    tokens = encoding.encode(prompt2)
    num_tokens = len(tokens)
    print(f"Number of tokens: {num_tokens}")

    generated_data = [choice.message.content for choice in response.choices]
    entries_dicts = [json.loads(entry) for entry in generated_data]
    df_generated = pd.DataFrame(entries_dicts)
    df_generated["id"] = range(batch * 128, (batch + 1) * 128)
    return df_generated


if __name__ == "__main__":
    accumulated_data = pd.DataFrame()
    current_dir = Path(__file__).parent
    data_path = current_dir.parent / "datas" / "synthetics.csv"

    batch = 0
    #79
    while batch < 5:
        df_generated = generate_synthetic_data(batch)
        if run_tests(df_generated):
            df_generated["mentor"] = ""
            df_generated["mentee"] = ""
            accumulated_data = pd.concat(
                [accumulated_data, df_generated], ignore_index=True
            )
            batch += 1
        print(batch)
    accumulated_data.to_csv(data_path, index=False)
