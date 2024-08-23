import pandas as pd
import json
import ast
from openai import OpenAI
import pandas as pd
from pathlib import Path

current_dir = Path(__file__).parent
path = current_dir.parent / "datas" / "synthesized_with_records.csv"
path_dict = current_dir.parent / "datas" / "matchings_profiles.json"
df = pd.read_csv(path)
synthesized_with_records_df = df
synthesized_with_records_df.head()

recommendations_dict = {}

def dict_transformer(liste):
    formated_list_to_dict = {}
    for x in range(len(liste)):
        if isinstance(liste[x], list):
            print("---------Type 1 liste------------------")
            if len(liste[x]):
                key = liste[x][0]
                value = list(liste[x][1])
                if key not in formated_list_to_dict.keys():
                    formated_list_to_dict[str(key)] = ''.join([char for char in value])
                
        elif isinstance(liste[x], dict):
            print("---------Type 2 json------------------")
            if "id" in liste[x].keys():
                key = liste[x]["id"]
                value = list(liste[x]["reason_of_recommendation"])
                if key not in formated_list_to_dict.keys():
                    formated_list_to_dict[str(key)] = ''.join([char for char in value])
            else:
                print("---------Type 3 dict------------------")
                key = list(liste[x].keys())[0]
                value = list(liste[x].values())
                if key not in formated_list_to_dict.keys():
                    formated_list_to_dict[str(key)] = ''.join([char for char in value])              
        else:
            print("---------Autres NON traité------------------")
            print(liste)
            pass
                
    return formated_list_to_dict
    
def convert_to_list(chaine):
    try:
        if isinstance(chaine, str):
            # Extraire la partie de la chaîne qui contient la liste
            start_index = chaine.find("[")
            end_index = chaine.rfind("]") + 1
            if start_index == -1 or end_index == -1:
                raise ValueError("Invalid input string: missing brackets")
            
            liste_chaine = chaine[start_index:end_index]
            
            # Vérifier que la chaîne n'est pas vide
            if not liste_chaine:
                raise ValueError("Extracted string is empty")
            
            # Convertir la chaîne en liste
            liste = ast.literal_eval(liste_chaine)
            liste_formated = dict_transformer(liste)
            
            return liste_formated
        else:
            return {}
    except (SyntaxError, ValueError) as e:
        print(f"Error converting string to list: {e}")
        return {}


def recommendation_update(synthesized_with_records):
    mentor_raw_dict={}
    mentee_raw_dict= {}
    for x in range (len(synthesized_with_records)):
        print("Current id------->",synthesized_with_records.iloc[x]["id"])
        mentor_raw = synthesized_with_records.iloc[x]["mentor"] #Here we recommand mentee
        mentee_raw = synthesized_with_records.iloc[x]["mentee"] #Here we recommand mentor
        if synthesized_with_records.iloc[x]["id"] not in recommendations_dict.keys():
            #recommendations_dict[str(synthesized_with_records.iloc[x]["id"])] = {}    
            if mentor_raw != '-1':
                #print("In mentor right fffffffffffffffffffff", mentor_raw)
                mentor_raw_dict = convert_to_list(mentor_raw)
                #print("In mentor right lllllllllllllllllll", mentor_raw_dict)
                data = {}
                for key, value in mentor_raw_dict.items():
                    if int(key) != x:
                        data[key] = value
                if data:
                    recommendations_dict[str(synthesized_with_records.iloc[x]["id"])] = data
        
            elif mentee_raw != "-1":
                #print("In mentor right fffffffffffffffffffff", mentee_raw)
                mentee_raw_dict = convert_to_list(mentee_raw)
                #print("In mentee right llllllllllll", mentee_raw_dict)
                data = {}
                for key, value in mentee_raw_dict.items():
                    if int(key) != x:
                        data[key] = value
                if data:
                    recommendations_dict[str(synthesized_with_records.iloc[x]["id"])] = data
        else:
            if mentor_raw != "-1" :
                mentor_raw_dict = convert_to_list(mentor_raw)
                fusion_dict = recommendations_dict[synthesized_with_records.iloc[x]["id"]]
                #print("------------------>",fusion_dict)
                data = {}
                for key, value in mentor_raw_dict.items():
                    if int(key) != x:
                        data[key] = value
                if data:
                    fusion_dict.update({k: v for k, v in data.items() if k not in fusion_dict})
                    recommendations_dict[str(synthesized_with_records.iloc[x]["id"])] = fusion_dict
    
            if mentee_raw_dict != "-1":
                mentee_raw_dict = convert_to_list(mentee_raw)
                fusion_dict = recommendations_dict[str(synthesized_with_records.iloc[x]["id"])]
                data = {}
                for key, value in mentee_raw_dict.items():
                    if int(key) != x:
                        data[key] = value
                if data:
                    fusion_dict.update({k: v for k, v in data.items() if k not in fusion_dict})
                    recommendations_dict[str(synthesized_with_records.iloc[x]["id"])] = fusion_dict
                
        #print("Clés du dictionnaire", recommendations_dict.keys())
        
    
    return recommendations_dict


dict_matching = recommendation_update(synthesized_with_records_df)
tf = open(path_dict, "w")
json.dump(dict_matching,tf)
tf.close()

