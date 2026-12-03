"""Verbatim copies of the [Attn] explanation and ERASER-format code of the original HateXplain.

Sources (https://github.com/hate-alert/HateXplain, commit 01d742279dac941981f53806154481c0e15ee686, "01d7422"):

- ``testing_with_rational.py``, lines 231-264: the part of ``standaloneEval_with_rational`` that keeps
  the attention of the unmasked positions, takes the top-k and builds one explanation dict per post.
  It is a fragment of a longer function, so it is wrapped here in ``topk_explanations``, whose
  parameters are the local variables the fragment reads; ``return list_dict`` closes it.
- ``Preprocess/dataCollect.py``, lines 166-205: ``convert_data`` (sufficiency / comprehensiveness inputs).
- ``Explainability_Calculation_NB.ipynb``, cell 11: ``find_ranges``, ``get_evidence`` and
  ``convert_to_eraser_format`` (ground truth in ERASER format).

Licence: MIT (see third_party/HateXplain/LICENSE).

The copied lines are unchanged; only the imports are written out (``json``, ``os`` and
``more_itertools as mit`` come from cell 4 of the notebook; ``LabelEncoder``, ``numpy``, ``pandas`` and
``tqdm`` from the two modules). The fragment loads ``Data/classes.npy`` from the working directory,
and ``convert_to_eraser_format`` writes with the platform's default encoding and newlines (tests may
shadow ``open`` in this module). Test oracle only: product code never imports it.
"""
import json
import os

import more_itertools as mit
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from tqdm import tqdm


def topk_explanations(post_id_all, attention_all, input_mask_all, logits_all_final, pred_labels, true_labels, topk):
    """``testing_with_rational.py`` lines 231-264 (inside ``standaloneEval_with_rational``)."""
    attention_vector_final=[]
    for x,y in zip(attention_all,input_mask_all):
        temp = []
        for x_ele,y_ele in zip(x,y):
            if(y_ele==1):
                temp.append(x_ele)
        attention_vector_final.append(temp)
    
    list_dict=[]
    
    for post_id,attention,logits,pred,ground_truth in zip(post_id_all,attention_vector_final,logits_all_final,pred_labels,true_labels):
#         if(ground_truth==1):
#             continue
        temp={}
        encoder = LabelEncoder()
        encoder.classes_ = np.load('Data/classes.npy')
        pred_label=encoder.inverse_transform([pred])[0]
        ground_label=encoder.inverse_transform([ground_truth])[0]
        temp["annotation_id"]=post_id
        temp["classification"]=pred_label
        temp["classification_scores"]={"hatespeech":logits[0],"normal":logits[1],"offensive":logits[2]}
        
        topk_indicies = sorted(range(len(attention)), key=lambda i: attention[i])[-topk:]
        
        temp_hard_rationales=[]
        for ind in topk_indicies:
            temp_hard_rationales.append({'end_token':ind+1,'start_token':ind})
        
        temp["rationales"]=[{"docid": post_id, 
                             "hard_rationale_predictions": temp_hard_rationales, 
                             "soft_rationale_predictions": attention,
                             #"soft_sentence_predictions":[1.0],
                             "truth":ground_truth}]
        list_dict.append(temp)
    return list_dict


def convert_data(test_data,params,list_dict,rational_present=True,topk=2):
    """this converts the data to be with or without the rationals based on the previous predictions"""
    """input: params -- input dict, list_dict -- previous predictions containing rationals
    rational_present -- whether to keep rational only or remove them only
    topk -- how many words to select"""
    
    temp_dict={}
    for ele in list_dict:
        temp_dict[ele['annotation_id']]=ele['rationales'][0]['soft_rationale_predictions']
    
    test_data_modified=[]
    
    for index,row in tqdm(test_data.iterrows(),total=len(test_data)):
        try:
            attention=temp_dict[row['Post_id']]
        except KeyError:
            continue
        topk_indices = sorted(range(len(attention)), key=lambda i: attention[i])[-topk:]
        new_text =[]
        new_attention =[]
        if(rational_present):
            if(params['bert_tokens']):
                new_attention =[0]
                new_text = [101]
            for i in range(len(row['Text'])):
                if(i in topk_indices):
                    new_text.append(row['Text'][i])
                    new_attention.append(row['Attention'][i])
            if(params['bert_tokens']):
                new_attention.append(0)
                new_text.append(102)
        else:
            for i in range(len(row['Text'])):
                if(i not in topk_indices):
                    new_text.append(row['Text'][i])
                    new_attention.append(row['Attention'][i])
        test_data_modified.append([row['Post_id'],new_text,new_attention,row['Label']])

    df=pd.DataFrame(test_data_modified,columns=test_data.columns)
    return df


# Explainability_Calculation_NB.ipynb, cell 11
# https://stackoverflow.com/questions/2154249/identify-groups-of-continuous-numbers-in-a-list
def find_ranges(iterable):
    """Yield range of consecutive numbers."""
    for group in mit.consecutive_groups(iterable):
        group = list(group)
        if len(group) == 1:
            yield group[0]
        else:
            yield group[0], group[-1]
            
# Convert dataset into ERASER format: https://github.com/jayded/eraserbenchmark/blob/master/rationale_benchmark/utils.py
def get_evidence(post_id, anno_text, explanations):
    output = []

    indexes = sorted([i for i, each in enumerate(explanations) if each==1])
    span_list = list(find_ranges(indexes))

    for each in span_list:
        if type(each)== int:
            start = each
            end = each+1
        elif len(each) == 2:
            start = each[0]
            end = each[1]+1
        else:
            print('error')

        output.append({"docid":post_id, 
              "end_sentence": -1, 
              "end_token": end, 
              "start_sentence": -1, 
              "start_token": start, 
              "text": ' '.join([str(x) for x in anno_text[start:end]])})
    return output

# To use the metrices defined in ERASER, we will have to convert the dataset
def convert_to_eraser_format(dataset, method, save_split, save_path, id_division):  
    final_output = []
    
    if save_split:
        train_fp = open(save_path+'train.jsonl', 'w')
        val_fp = open(save_path+'val.jsonl', 'w')
        test_fp = open(save_path+'test.jsonl', 'w')
            
    for tcount, eachrow in enumerate(dataset):
        
        temp = {}
        post_id = eachrow[0]
        post_class = eachrow[1]
        anno_text_list = eachrow[2]
        majority_label = eachrow[1]
        
        if majority_label=='normal':
            continue
        
        all_labels = eachrow[4]
        explanations = []
        for each_explain in eachrow[3]:
            explanations.append(list(each_explain))
        
        # For this work, we have considered the union of explanations. Other options could be explored as well.
        if method == 'union':
            final_explanation = [any(each) for each in zip(*explanations)]
            final_explanation = [int(each) for each in final_explanation]
        
            
        temp['annotation_id'] = post_id
        temp['classification'] = post_class
        temp['evidences'] = [get_evidence(post_id, list(anno_text_list), final_explanation)]
        temp['query'] = "What is the class?"
        temp['query_type'] = None
        final_output.append(temp)
        
        if save_split:
            if not os.path.exists(save_path+'docs'):
                os.makedirs(save_path+'docs')
            
            with open(save_path+'docs/'+post_id, 'w') as fp:
                fp.write(' '.join([str(x) for x in list(anno_text_list)]))
            
            if post_id in id_division['train']:
                train_fp.write(json.dumps(temp)+'\n')
            
            elif post_id in id_division['val']:
                val_fp.write(json.dumps(temp)+'\n')
            
            elif post_id in id_division['test']:
                test_fp.write(json.dumps(temp)+'\n')
            else:
                print(post_id)
    
    if save_split:
        train_fp.close()
        val_fp.close()
        test_fp.close()
        
    return final_output
