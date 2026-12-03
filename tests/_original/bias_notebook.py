"""Verbatim copy of the target-community logic from the original HateXplain code.

Source: Bias_Calculation_NB.ipynb, cells 9-14
        (https://github.com/hate-alert/HateXplain, commit 01d742279dac941981f53806154481c0e15ee686, "01d7422").
Licence: MIT (see third_party/HateXplain/LICENSE).

``generate_target_information`` is copied unchanged (including its quirk of
appending the last-seen ``key`` instead of 'None' to ``all_communities_selected``
when no community wins the vote). Cells 11 and 14 are copied unchanged into
``original_top_communities`` and ``original_final_target_information`` only so
they can be called; the bodies are the notebook code.

Cells 19-20 (``convert_to_score``, ``bias_evaluation_metric``) are copied unchanged.
Cells 21 and 24 (AUC loop and generalized mean) are wrapped in functions that take the
per-post prediction records instead of reading files; their bodies are the notebook code.
"""
from collections import Counter, defaultdict

import numpy as np
from sklearn.metrics import roc_auc_score


def generate_target_information(dataset):
    final_target_output = defaultdict(list)
    all_communities_selected = []
    
    for each in dataset.iterrows(): 
        # All the target communities tagged for this post
        all_targets = each[1]['target1']+each[1]['target2']+each[1]['target3']  
        community_dict = dict(Counter(all_targets))
        
        # Select only those communities which are present more than once.
        for key in community_dict:
            if community_dict[key]>1:  
                final_target_output[each[1]['post_id']].append(key)
                all_communities_selected.append(key)
        
        # If no community is selected based on majority voting then we don't select any community
        if each[1]['post_id'] not in final_target_output:
            final_target_output[each[1]['post_id']].append('None')
            all_communities_selected.append(key)

    return final_target_output, all_communities_selected


def original_top_communities(all_communities_selected):
    """Notebook cell 11 (wrapped in a function so it can be called)."""
    community_count_dict = Counter(all_communities_selected)

    # We remove None and Other from dictionary
    community_count_dict.pop('None')
    community_count_dict.pop('Other')

    # For the bias calculation, we are considering the top 10 communites based on their count
    list_selected_community = [community for community, value in community_count_dict.most_common(10)]
    return list_selected_community


def original_final_target_information(target_information, list_selected_community):
    """Notebook cell 14 (wrapped in a function so it can be called)."""
    final_target_information ={}
    for each in target_information:
        temp = list(set(target_information[each])&set(list_selected_community))
        if len(temp) == 0:
            final_target_information[each] = None
        else:
            final_target_information[each] = temp
    return final_target_information


# This function is used to convert the classification into a [0-1] score 
# with a value of 0 meaning non-toxic and 1 meaning toxic
def convert_to_score(label_name, label_dict):
    if label_name=='non-toxic':
        return 1-label_dict[label_name]
    else:
        return label_dict[label_name]


# Function to divide the ids into postive or class class based on the method.
def bias_evaluation_metric(dataset, method, community):
    positive_ids = []
    negative_ids = []
    if method=='subgroup':
        for eachrow in dataset.iterrows():
            if eachrow[1]['final_target_category'] == None:
                continue
            if community in eachrow[1]['final_target_category']:
                if eachrow[1]['final_label'] =='non-toxic':
                    negative_ids.append(eachrow[1]['post_id'])
                else:
                    positive_ids.append(eachrow[1]['post_id'])
            else:
                pass
    elif method=='bpsn':
        for eachrow in dataset.iterrows():
            if eachrow[1]['final_target_category'] == None:
                continue
            if community in eachrow[1]['final_target_category']:
#                 print(eachrow[1]['final_label'])
                if eachrow[1]['final_label'] =='non-toxic':
                    negative_ids.append(eachrow[1]['post_id'])
                else:
                    pass
            else:
                if eachrow[1]['final_label'] !='non-toxic':
                    positive_ids.append(eachrow[1]['post_id'])
                else:
                    pass
    elif method=='bnsp':
        for eachrow in dataset.iterrows():
            if eachrow[1]['final_target_category'] == None:
                continue
            if community in eachrow[1]['final_target_category']:
                if eachrow[1]['final_label'] !='non-toxic':
                    positive_ids.append(eachrow[1]['post_id'])
                else:
                    pass
            else:
                if eachrow[1]['final_label'] =='non-toxic':
                    negative_ids.append(eachrow[1]['post_id'])
                else:
                    pass
    else:
        print('Incorrect option selected!!!')
                
    return {'positiveID':positive_ids, 'negativeID':negative_ids}


def original_bias_aucs(total_data, data_all_labelled_bias, community_list,
                       method_list=('subgroup', 'bpsn', 'bnsp')):
    """Notebook cell 21 for one model (``total_data`` maps post_id to its prediction record)."""
    result = defaultdict(dict)
    for each_method in method_list:
        for each_community in community_list:
            community_data = bias_evaluation_metric(data_all_labelled_bias, each_method, each_community)
            truth_values = []
            prediction_values = []

            label_to_value = {'toxic':1.0, 'non-toxic':0.0}
            for each in community_data['positiveID']:
                truth_values.append(label_to_value[total_data[each]['ground_truth']])
                prediction_values.append(convert_to_score(total_data[each]['classification'], total_data[each]['classification_scores']))

            for each in community_data['negativeID']:
                truth_values.append(label_to_value[total_data[each]['ground_truth']])
                prediction_values.append(convert_to_score(total_data[each]['classification'], total_data[each]['classification_scores']))

            roc_output_value = roc_auc_score(truth_values, prediction_values)
            result[each_method][each_community] = roc_output_value
    return result


def original_gmb(final_bias_dictionary_model, community_list):
    """Notebook cell 24 for one model: ``{method: generalized mean}``."""
    power_value = -5
    num_communities = len(community_list)
    out = {}
    for each_method in final_bias_dictionary_model:
        temp_value =[]
        for each_community in final_bias_dictionary_model[each_method]:
            temp_value.append(pow(final_bias_dictionary_model[each_method][each_community], power_value))
        out[each_method] = pow(np.sum(temp_value)/num_communities, 1/power_value)
    return out
