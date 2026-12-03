"""Verbatim copy of ``Vocab_own`` and ``encodeData`` of the original HateXplain code.

Source: TensorDataset/datsetSplitter.py, lines 16-75 (the brief says 16-69, which cuts encodeData in half)
        (https://github.com/hate-alert/HateXplain, commit 01d742279dac941981f53806154481c0e15ee686, "01d7422").
Licence: MIT (see third_party/HateXplain/LICENSE).

The class and function bodies are copied unchanged (``encodeData`` keeps both
its BERT and non-BERT branches). Only the imports are reduced to what these two
definitions use (the original module also imports gensim and the data
collection code). Test oracle only: product code never imports it.
"""
from tqdm import tqdm
import numpy as np


class Vocab_own():
    def __init__(self,dataframe, model):
        self.itos={}
        self.stoi={}
        self.vocab={}
        self.embeddings=[]
        self.dataframe=dataframe
        self.model=model
    
    ### load embedding given a word and unk if word not in vocab
    ### input: word
    ### output: embedding,word or embedding for unk, unk
    def load_embeddings(self,word):
        try:
            return self.model[word],word
        except KeyError:
            return self.model['unk'],'unk'
    
    ### create vocab,stoi,itos,embedding_matrix
    ### input: **self
    ### output: updates class members
    def create_vocab(self):
        count=1
        for index,row in tqdm(self.dataframe.iterrows(),total=len(self.dataframe)):
            for word in row['Text']:
                vector,word=self.load_embeddings(word)      
                try:
                    self.vocab[word]+=1
                except KeyError:
                    if(word=='unk'):
                        print(word)
                    self.vocab[word]=1
                    self.stoi[word]=count
                    self.itos[count]=word
                    self.embeddings.append(vector)
                    count+=1
        self.vocab['<pad>']=1
        self.stoi['<pad>']=0
        self.itos[0]='<pad>'
        self.embeddings.append(np.zeros((300,), dtype=float))
        self.embeddings=np.array(self.embeddings)
        print(self.embeddings.shape)

    
    
def encodeData(dataframe,vocab,params):
    tuple_new_data=[]
    for index,row in tqdm(dataframe.iterrows(),total=len(dataframe)):
        if(params['bert_tokens']):
            tuple_new_data.append((row['Text'],row['Attention'],row['Label']))
        else:   
            list_token_id=[]
            for word in row['Text']:
                try:
                    index=vocab.stoi[word]
                except KeyError:
                    index=vocab.stoi['unk']
                list_token_id.append(index)
            tuple_new_data.append((list_token_id,row['Attention'],row['Label']))
    return tuple_new_data
