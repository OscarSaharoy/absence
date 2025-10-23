import argparse
import datetime
import glob
import random

import pandas.io.parsers
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.cm as cm

plt.rcParams["font.family"] = "Georgia"


def read_csv(csv_location: str) -> pd.DataFrame:
    return pandas.read_csv(csv_location, header=0)


def absence_vs_school_time(overall_df):
    df = overall_df[overall_df.school_time != "x"]
    df["school_time"] = df["school_time"].astype(float)
    df = df[df.school_time.between(24, 46)]
    
    df["bin"] = pd.cut(df.school_time, [24, 26, 28, 30, 32, 34, 36, 38, 40, 42, 44, 46], right=True, include_lowest=True)
    agg = df.groupby('bin')['sess_unauthorised_percent'].mean().reset_index(name='avg')

    plt.bar(agg['bin'].astype(str), agg['avg'], width=0.8, color='skyblue', edgecolor='black')
    plt.xlabel('School Time (hours)')
    plt.ylabel('Percentage of Unauthorised Missed Sessions')
    plt.title('Average Unauthorised Absence by School Time')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.show()


def absence_vs_young_carers(overall_df):
    df = overall_df
    df["carer_percent"] = df["% of pupils who are a young carer"]
    df = df[df.carer_percent != "z"]
    df["carer_percent"] = df["carer_percent"].astype(float)

    df["bin"] = pd.cut(df.carer_percent, [0, 1, 2, 3, 4, 5, 6, 7], right=True, include_lowest=True)
    agg = df.groupby('bin')['sess_unauthorised_percent'].mean().reset_index(name='avg')
    
    plt.bar(agg['bin'].astype(str), agg['avg'], width=0.8, color='skyblue', edgecolor='black')
    plt.xlabel('% of Young Carers')
    plt.ylabel('Percentage of Unauthorised Missed Sessions')
    plt.title('Average Unauthorised Absence by Young Carer Predominance')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.show()


def absence_vs_language(overall_df):
    df = overall_df
    df["esl"] = df["% of pupils whose first language is known or believed to be other than English"]

    df["bin"] = pd.cut(df.esl, [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100], right=True, include_lowest=True)
    agg = df.groupby('bin')['sess_unauthorised_percent'].mean().reset_index(name='avg')
    std = df.groupby('bin')['sess_unauthorised_percent'].std().reset_index(name='std')
    
    plt.bar(agg['bin'].astype(str), agg['avg'], width=0.8, color='skyblue', edgecolor='black')
    plt.xlabel('% of English Second Language Students')
    plt.ylabel('Percentage of Unauthorised Missed Sessions')
    plt.title('Average Unauthorised Sessions by English Second Language Frequency')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.show()


# Extract numeric lower bound from 'school_size'
def extract_lower_bound(size_str):
    if 'Up to' in size_str:
        return 0
    elif 'and over' in size_str:
        return int(size_str.split()[0])
    else:
        return int(size_str.split()[0])

def absence_vs_school_size(overall_df):
    df = overall_df

    agg = df.groupby('school_size')['sess_unauthorised_percent'].mean().reset_index(name='avg')
    agg['size_key'] = agg['school_size'].apply(extract_lower_bound)
    agg_sorted = agg.sort_values(by='size_key').drop(columns='size_key')

    std = df.groupby('school_size')['sess_unauthorised_percent'].std().reset_index(name='std')
    std['size_key'] = std['school_size'].apply(extract_lower_bound)
    std_sorted = std.sort_values(by='size_key').drop(columns='size_key')
    
    plt.bar(agg_sorted['school_size'], agg_sorted['avg'], width=0.8, color='skyblue', edgecolor='black', yerr=std_sorted["std"])
    plt.xlabel('School Size')
    plt.ylabel('Percentage of Unauthorised Missed Sessions')
    plt.title('Average Unauthorised Sessions by School Size')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.show()


def absence_vs_school_type(overall_df):
    df = overall_df

    selective = df[df.admissions_policy == "Selective"]
    non_selective = df[df.admissions_policy != "Selective"]

    selective_avg = selective.sess_unauthorised_percent.mean()
    selective_std = selective.sess_unauthorised_percent.std()
    non_selective_avg = non_selective.sess_unauthorised_percent.mean()
    non_selective_std = non_selective.sess_unauthorised_percent.std()

    print(len(non_selective[non_selective.sess_unauthorised_percent > selective_avg]))
    print(len(non_selective[non_selective.sess_unauthorised_percent <= selective_avg]))

    print(len(selective[selective.sess_unauthorised_percent > selective_avg]))
    print(len(selective[selective.sess_unauthorised_percent <= selective_avg]))
    
    plt.bar(["Selective", "Non-selective"], [selective_avg, non_selective_avg], width=0.8, color='skyblue', edgecolor='black', yerr=[selective_std, non_selective_std])
    plt.xlabel('School Selection Policy')
    plt.ylabel('Percentage of Unauthorised Missed Sessions')
    plt.title('Average Unauthorised Sessions by School Selectivity')
    plt.xticks(rotation=45, ha='right')
    plt.show()


def absence_vs_region(overall_df):
    df = overall_df

    agg = df.groupby('region_name_x')['sess_unauthorised_percent'].mean().reset_index(name='avg')
    agg_sorted = agg.sort_values(by='avg')
    
    plt.bar(agg_sorted['region_name_x'], agg_sorted['avg'], width=0.8, color='skyblue', edgecolor='black')
    plt.xlabel('Region')
    plt.ylabel('Percentage of Unauthorised Missed Sessions')
    plt.title('Average Unauthorised Absence by Region')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.show()


def case_studies(overall_df):
    df = overall_df

    examples = df[df.admissions_policy != "Selective"]
    examples = examples[df.school_size == "901 to 1000 pupils"]
    examples = examples[df["% of pupils whose first language is known or believed to be other than English"] > 20]
    examples = examples.sort_values(by="sess_overall_percent")
    examples = examples[examples.school_name_x != "x"]
    examples = examples[examples.school_name_x != "z"]
    examples = examples.assign(colour="palegreen")
    examples = examples.head(10)

    bad_examples = df[df.admissions_policy == "Selective"]
    bad_examples = bad_examples[df["% of pupils whose first language is known or believed to be other than English"] < 20]
    bad_examples = bad_examples.sort_values(by="sess_overall_percent")
    bad_examples = bad_examples[bad_examples.school_name_x != "x"]
    bad_examples = bad_examples[bad_examples.school_name_x != "z"]
    bad_examples = bad_examples[bad_examples.school_name_x != "St George's School"]
    bad_examples = bad_examples.assign(colour="coral")
    bad_examples = bad_examples.drop_duplicates(subset="school_name_x").tail(10)

    case_studies = pd.concat([examples, bad_examples])
    
    plt.bar(case_studies.school_name_x, case_studies.sess_overall_percent, width=0.8, color=case_studies.colour, edgecolor='black')
    plt.xlabel('School Name')
    plt.ylabel('Percentage of Missed Sessions')
    plt.title('Absence Case Study Schools')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.show()


def absence_vs_deprivation(overall_df):
    df = overall_df

    df["bin"] = pd.cut(df.deprivation_score, [0, .1, .2, .3, .4, .5, .6, .7], right=True, include_lowest=True)
    agg = df.groupby('bin')['sess_unauthorised_percent'].mean().reset_index(name='avg')
    
    plt.bar(agg['bin'].astype(str), agg['avg'], width=0.8, color='skyblue', edgecolor='black')
    plt.xlabel('Income Deprivation Affecting Children Index (IDACI)')
    plt.ylabel('Percentage of Unauthorised Missed Sessions')
    plt.title('Average Unauthorised Absence by IDACI')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.show()


def absence(overall_df):
    df = overall_df

    df["bin"] = pd.cut(df.sess_overall_percent, [0, .5, 1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5, 5.5, 6, 6.5, 7, 7.5, 8, 8.5, 9, 9.5, 10], right=True, include_lowest=True)
    agg = df.groupby('bin')['sess_unauthorised_percent'].count().reset_index(name='count')
    
    plt.bar(agg['bin'].astype(str), agg['count'], width=0.8, color='skyblue', edgecolor='black')
    plt.xlabel('Percentage of Missed Sessions')
    plt.ylabel('Number of Schools')
    plt.title('Frequency of Overall Absence Rates')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.show()



def main():
    absence_df = read_csv("./data/1_absence_2term_school.csv")
    census_df = read_csv("./data/spc_school_level_underlying_data_2025.csv")
    lsoa_df = read_csv("./data/lsoa_map.csv")
    income_deprivation_df = read_csv("./data/societal-wellbeing_imd2019_indices(1).csv")
    housing_deprivation_df = read_csv("./data/housing_barrier_deprivation.csv")

    overall_df = pd.merge(absence_df, census_df, how="inner", left_on="school_urn", right_on="urn")
    overall_df = pd.merge(overall_df, lsoa_df, how="left", left_on="school_urn", right_on="URN")
    overall_df = pd.merge(overall_df, income_deprivation_df, how="left", left_on="LSOA (name)", right_on="lsoa")
    overall_df = pd.merge(overall_df, housing_deprivation_df, how="left", left_on="LSOA (name)", right_on="lsoa")

    absence_vs_school_time(overall_df)
    absence_vs_young_carers(overall_df)
    absence_vs_language(overall_df)
    absence_vs_school_size(overall_df)
    absence_vs_school_type(overall_df)
    absence_vs_region(overall_df)
    case_studies(overall_df)
    absence_vs_deprivation(overall_df)
    absence(overall_df)

main()

