import json
import os
from openai import OpenAI
import pandas as pd
from pathlib import Path

current_dir = Path(__file__).parent
path = current_dir.parent / "datas" / "synthetics.csv"
df = pd.read_csv(path)
original_synthesized_df = df
df = df.drop(
    columns=["id", "gender", "number_connections"]
)

client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

def balance(mentors, mentees):
    if mentors > 1.2 * mentees:
        return "NEED TO ADD MORE MENTEES!! Classify this entry as a mentee, and respond in json format with an empty string in the mentee field and a -1 in the mentor field."
    if mentees > 1.5 * mentors:
        return "NEED TO ADD MORE MENTORS!! Classify this entry as a mentor, and return this entry with an empty string in the mentor field and a -1 in the mentee field."
    return "have a good balance."

def classify_roles(x, df):
    needs_conditions = ["Be mentored", "Receive training", "I'm seeking mentorship"]
    offers_conditions = ["Be a mentor", "Provide training", "I'm looking to provide mentorship", "Finance projects"]
    both_conditions = ["Be a mentor and be mentored", "I'm seeking and looking to provide mentorship","I'm looking for collaborators","Identify collaborator(s)"]
    data = {"mentor": [""],"mentee": [""]}
    raw = df.iloc[x]
    role = raw['reason_name']
    #print (role)
    if role in needs_conditions:
        data = {
            "mentor": [""],
            "mentee": [-1]
        }
    elif role in offers_conditions:
        data = {
            "mentor": [-1],
            "mentee": [""]
        }
    elif role in both_conditions:
         data = {
            "mentor": [-1],
            "mentee": [-1]
        }
    entry_classified = pd.DataFrame(data)
    return entry_classified

def update_classification_in_df():
    total_mentors, total_mentees = 0, 0
    rows_classified = []
    for x in range(len(original_synthesized_df)):
        print (x)
        balance_classifications = balance(total_mentors, total_mentees)
        print(balance_classifications)
        entry_classified = classify_roles(x, original_synthesized_df)
        #display(entry_classified["mentor"].iloc[0])
        rows_classified.append(entry_classified.iloc[0].to_dict())
        if entry_classified["mentee"].iloc[0] == -1 and entry_classified["mentor"].iloc[0] == -1:
            total_mentors += 1
            total_mentees += 1
        elif entry_classified["mentee"].iloc[0] == -1:
            total_mentors += 1
        elif entry_classified["mentor"].iloc[0] == -1:
            total_mentees += 1
        print(f" Mentee: {total_mentees}\nMentor:{total_mentors}")
    df_classified = pd.DataFrame(rows_classified)
    print(total_mentees, total_mentors)
    return df_classified

df_classified = update_classification_in_df()
original_synthesized_df["mentor"] = df_classified["mentor"]
original_synthesized_df["mentee"] = df_classified["mentee"]

offering_mentorship = original_synthesized_df[original_synthesized_df["mentor"] == -1]
seeking_mentor = original_synthesized_df[original_synthesized_df["mentee"] == -1]

updated_path = current_dir.parent / "datas" / "classified_synthetics.csv"
updated_path_offering = current_dir.parent / "datas" / "offering_mentorships.csv"
updated_path_seeking = current_dir.parent / "datas" / "seeking_mentors.csv"

original_synthesized_df.to_csv(updated_path, index=False)
offering_mentorship.to_csv(updated_path_offering, index=False)
seeking_mentor.to_csv(updated_path_seeking, index=False)

