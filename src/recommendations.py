import ast
import json
import os
from pathlib import Path
from typing import List
from openai import OpenAI
import openai
import pandas as pd
import tiktoken

current_dir = Path(__file__).parent
path = current_dir.parent / "datas" / "offering_mentorships.csv"
df_mentors = pd.read_csv(path)
path = current_dir.parent / "datas" / "seeking_mentors.csv"
df_mentees = pd.read_csv(path)
columns_to_keep = [
    "area_of_expertise",
    "reason_name",
    "skills",
    "description_your_self",
    "activities",
    "id",
    "mentor",
    "mentee",
]
df_mentors_input = df_mentors[columns_to_keep]
df_mentees_input = df_mentees[columns_to_keep]

client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
encoding = tiktoken.encoding_for_model("gpt-3.5-turbo")

def give_recommendations(
    entry: str, context: str, entry_status: List[str], recommendation_status: List[str]
):
    prompt = f"""
Given an individual's profile as a {entry_status[0]} and a list of their peers, your task is to recommend 5 suitable {recommendation_status[0]}s. 
The profile and peers are part of an organization where individuals are being matched based on mentor/mentee compatibility. 

Focus on usefulness: Recommendations should be based on the mentors' ability to help their mentees; these profiles, which are sent to you in the form of CSV strings,
will include fields based on the area of expertise, the reason the person joined the organization, the person's description, skills and activities the person can offer or needs.
So, please recommend 5 {recommendation_status[0]}s for the {entry_status[0]} I'm about to give you. Rest assured that the recommendations are in the same area of expertise.

Your response should be in JSON format, with a key {entry_status[0]} having a value of 5 IDs associated with the most appropriate {recommendation_status[0]}. Give the reasons for each recommendation in simple sentences.
This will look like {entry_status[0]} : [(id,reason_of_recommendation),(id,reason_of_recommendation),(id,reason_of_recommendation),(id,reason_of_recommendation),(id,reason_of_recommendation)], replacing the 'id' with the recommended IDs and reason_of_recommendation by simple sentences that explain the reason of recommendation. 
Don't include any newline characters
in the response, make sure it's in {entry_status[0]} format: [(id,reason_of_recommendation),(id,reason_of_recommendation),(id,reason_of_recommendation),(id,reason_of_recommendation),(id,reason_of_recommendation)], simply replacing the word "id" with your recommendations and reason_of_recommendation with your explanation. Make sure that the recommended ids are different from the {entry_status[0]} id.

This is the {entry_status[0]} you'll be focusing on. You'll be recommending the top 5 {recommendation_status[0]}, so don't forget to study this entry
to see the {entry_status[1]} and choose the best {recommendation_status[0]} accordingly. Both {entry_status[0]} and {recommendation_status[0]}s
include fields for "area_of_expertise", "reason_name", "skills", "description_your_self", "activities", "mentor", "mentee" and "id". In your recommendation, you should look for 
compatibility between {entry_status[0]} and {recommendation_status[0]}s. 
{entry}

Here are their peers -- find the 5 that are most suited to be {recommendation_status[0]}s for the previous entry:
{context}

"""
    prompt_length = encoding.encode(prompt)
    if len(prompt_length) > 16385:
        prompt = f"In json format, please return {entry_status[0]}: [-1, -1]"
    response = client.chat.completions.create(
        messages=[{"role": "user", "content": prompt}],
        model="gpt-3.5-turbo-0125",
        n=1,
        temperature=0.6,
        response_format={"type": "json_object"},
    )
    generated_data = [choice.message.content for choice in response.choices]
    recommendation_dicts = [json.loads(entry) for entry in generated_data]
    entry_with_recommendations = pd.DataFrame(recommendation_dicts)
    print(len(prompt_length))
    print("Entry recommendations",entry_with_recommendations)
    return entry_with_recommendations

def update_context(index, context_size, df: pd.DataFrame):
    if index >= len(df):
        index = index - len(df)
    end = index + context_size
    if end >= len(df):
        overflow = end - len(df)
        current_context_df = pd.concat([df.iloc[index:], df.iloc[:overflow]])
    else:
        current_context_df = df.iloc[index:end]
    return current_context_df.to_csv(index=False)


def update_recommendations():
    rows_recommended = []
    current_context = ""
    current_entry = ""
    context_size = 5
    status = [
        ["mentor", "ir abilities"],
        ["mentee", " skills they want their mentor to have"],
    ]

    for x in range(len(df_mentors)):  # recommend mentees
        if x % context_size == 0 or x == 0:
            current_context = update_context(x, context_size, df_mentees_input)
        current_entry = df_mentors_input.iloc[x : x + 1].to_csv(index=False)
        entry_recommendations = give_recommendations(
            current_entry, current_context, status[0], status[1]
        )
        rows_recommended.append(entry_recommendations.iloc[0].to_dict())
        print(x)
    df_mentee_recs = pd.DataFrame(rows_recommended)

    rows_recommended = []
    current_context = ""
    current_entry = ""

    for x in range(len(df_mentees)):  # recommend mentors
        if x % context_size == 0 or x == 0:
            current_context = update_context(x, context_size, df_mentors_input)
        current_entry = df_mentees_input.iloc[x : x + 1].to_csv(index=False)
        entry_recommendations = give_recommendations(
            current_entry, current_context, status[1], status[0]
        )
        rows_recommended.append(entry_recommendations.iloc[0].to_dict())
        count = x + len(df_mentors)
        print(count)
    df_mentor_recs = pd.DataFrame(rows_recommended)

    print(df_mentor_recs.columns)
    print(df_mentee_recs.columns)

    df_mentors["mentee"] = df_mentor_recs["mentee"]
    df_mentees["mentor"] = df_mentee_recs["mentor"]
    combined_recs = pd.concat([df_mentors, df_mentees])
    combined_df_sorted = combined_recs.sort_values(by="id")

    combined_df_sorted.to_csv(
        current_dir.parent / "datas" / "synthesized_with_records.csv", index=False
    )

update_recommendations()
