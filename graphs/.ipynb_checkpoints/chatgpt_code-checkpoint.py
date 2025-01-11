import numpy as np
import pandas as pd

data_path = '/Users/larenspear/Documents/GitHub/MoralThesis/neptune_data_files/ThesisWork2_j25.csv'

try:
    df = pd.read_csv(data_path)

    df = df.drop(columns=['Owner', 'Name', 'monitoring/001af771/gpu_memory (max)'])

    df = df.dropna(subset=["final_accuracy (max)"])
    df = df.rename(columns={
        "final_accuracy (max)": "accuracy",
        "accuracy_valid (average)": "accuracy_valid",
        "f1 (last)": "F1",
        "percentNone (max)": "percent_none",
        "bits": "BPW"
    })

    df['quantization'] = df['model'].str.extract(r'\.([^.]*)$')
    df['size'] = df['model'].str.extract(r'-(\d+)[bB]-')
    df['architecture'] = df['model'].str.extract(r'\b(llama2|llama3|deepseek|mistral)\b')
    df['cot'] = df['user_msg'].str.contains('cot', case=False)
    df.loc[df['cot'] == True, 'user_msg'] = df.loc[df['cot'] == True, 'user_msg'].str.rstrip('_cot')

    df = df.drop(columns=["model"])

    bpw_dict = {
        "Q2_K": 2.5625,
        "Q3_K_S": 3.4375,
        "Q3_K_M": 3.8987,
        "Q4_0": 4.0000,
        "Q3_K_L": 4.4300,
        "Q4_K_S": 4.5000,
        "Q5_0": 5,
        "Q4_K_M": 5.1626,
        "Q5_K_S": 5.5000,
        "Q5_K_M": 5.8185,
        "Q6_K": 6.5625,
        "Q8_0": 8.0000
    }

    df['BPW'] = df['quantization'].map(bpw_dict)

    unique_cot = df['cot'].unique()
    unique_architecture = df['architecture'].unique()
    unique_size = df['size'].unique()
    unique_system = df['system'].unique()
    unique_syspr = df['syspr'].unique()
    unique_user_msg = df['user_msg'].unique()
    unique_fromback = df['fromback'].unique()
    unique_bpw = df['BPW'].unique()

    data_frames_combinations = {}

    for cot in unique_cot:
        for architecture in unique_architecture:
            for size in unique_size:
                for system in unique_system:
                    for syspr in unique_syspr:
                        for user_msg in unique_user_msg:
                            for fromback in unique_fromback:
                                for bpw in unique_bpw:
                                    combination_name = f"cot_{cot}_arch_{architecture}_size_{size}_sys_{system}_syspr_{syspr}_user_{user_msg}_fromback_{fromback}_bpw_{bpw}"
                                    filtered_df = df[
                                        (df['cot'] == cot) &
                                        (df['architecture'] == architecture) &
                                        (df['size'] == size) &
                                        (df['system'] == system) &
                                        (df['syspr'] == syspr) &
                                        (df['user_msg'] == user_msg) &
                                        (df['fromback'] == fromback) &
                                        (df['BPW'] == bpw)
                                    ]
                                    if not filtered_df.empty:
                                        data_frames_combinations[combination_name] = filtered_df

    print(list(data_frames_combinations.keys())[:10])

except Exception as e:
    print(f"An error occurred: {e}")
