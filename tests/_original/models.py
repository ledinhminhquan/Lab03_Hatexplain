"""Verbatim copy of the non-BERT models of the original HateXplain code.

Source: Models/otherModels.py, lines 1-3 and 6 (imports, ``debug``), 9-12 (``global_max_pooling``),
        16-68 (``BiRNN``), 90-118 (``CNN_GRU``) and 120-166 (``BiAtt_RNN``), and
        Models/attentionLayer.py, lines 67-131 (``Attention_LBSA``)
        (https://github.com/hate-alert/HateXplain, commit 01d742279dac941981f53806154481c0e15ee686, "01d7422").
Licence: MIT (see third_party/HateXplain/LICENSE).

Class and function bodies are copied unchanged. Left out: ``LSTM_bad`` and the ``__main__`` block
of otherModels.py; the other attention layers of attentionLayer.py (``Attention_LBSA_sigmoid`` is
only built for ``attention='sigmoid'``, which no configuration uses); and the imports
``from Models.attentionLayer import *`` (``Attention_LBSA`` is copied here instead) and
``from .utils import masked_cross_entropy`` (only reached when ``labels`` are passed with
``train_att``, which the tests never do). Test oracle only: product code never imports it.
"""
import torch
import torch.nn as nn
import numpy as np
debug =False


class Attention_LBSA(nn.Module):
    def __init__(self, feature_dim, step_dim, bias=True, **kwargs):
        super(Attention_LBSA, self).__init__(**kwargs)
        
        self.supports_masking = True

        self.bias = bias
        self.feature_dim = feature_dim
        self.step_dim = step_dim
        self.features_dim = 0
        
        weight = torch.zeros(feature_dim, feature_dim)
        nn.init.xavier_uniform_(weight)
        self.weight = nn.Parameter(weight)
        context=torch.zeros(feature_dim, 1)
        nn.init.xavier_uniform_(context)
        self.context_vector=nn.Parameter(context)
        if bias:
            self.b = nn.Parameter(torch.zeros(feature_dim))
        
    def forward(self, x, mask=None):
        feature_dim = self.feature_dim
        step_dim = self.step_dim

        temp=x.contiguous().view(-1, feature_dim)
        if(debug):
            print("temp",temp.shape)
            print("weight",self.weight.shape)
        eij = torch.mm(temp, self.weight)
        if(debug):
            print("eij step 1",eij.shape)
        #eij = eij.view(-1, step_dim)
        if(debug):
            print("eij step 2",eij.shape)
        if self.bias:
            eij = eij + self.b
        eij = torch.tanh(eij)
        
        ### changedstep
        eij = torch.mm(eij, self.context_vector)
        if(debug):
            print("eij step 3",eij.shape)
            print("context_vector",self.context_vector.shape)
        eij = eij.view(-1, step_dim)

#         a = torch.exp(eij)
#         if(debug==True):
#             print("a shape",a.shape)
#             print("mask shape",mask.shape)
#         if mask is not None:
#             a = a * mask

#         a = a /(torch.sum(a, 1, keepdim=True) + 1e-10)

        eij[~mask] = float('-inf')
        a=torch.softmax(eij, dim=1)
        
        if(debug):
            print("attention",a.shape)
        
        weighted_input = x * torch.unsqueeze(a, -1)
        if(debug):
            print("weighted input",weighted_input.shape)
        
        return torch.sum(weighted_input, 1),a


def global_max_pooling(tensor, dim, topk):
    """Global max pooling"""
    ret, _ = torch.topk(tensor, topk, dim)
    return ret


class BiRNN(nn.Module):  
    def __init__(self,args,embeddings):
        super(BiRNN, self).__init__()
        self.hidden_size = args['hidden_size']
        self.batch_size = args['batch_size']
        self.drop_embed=args['drop_embed']
        self.drop_fc=args['drop_fc']
        self.embedsize=args["embed_size"]
        self.drop_hidden=args['drop_hidden']
        self.seq_model_name=args["seq_model"]
        self.weights =args["weights"]
        self.embedding = nn.Embedding(args["vocab_size"], self.embedsize)
        self.embedding.weight = nn.Parameter(torch.tensor(embeddings.astype(np.float32), dtype=torch.float32))
        self.embedding.weight.requires_grad = args["train_embed"]
        if(args["seq_model"]=="lstm"):
            self.seq_model = nn.LSTM(args["embed_size"], self.hidden_size, bidirectional=True, batch_first=True,dropout=self.drop_hidden)
        elif(args["seq_model"]=="gru"):
            self.seq_model = nn.GRU(args["embed_size"], self.hidden_size, bidirectional=True, batch_first=True,dropout=self.drop_hidden) 
        self.linear1 = nn.Linear(2 * self.hidden_size, self.hidden_size)
        self.linear2 = nn.Linear(self.hidden_size, args['num_classes'])
        self.dropout_embed = nn.Dropout2d(self.drop_embed)
        self.dropout_fc = nn.Dropout(self.drop_fc)
        self.num_labels=args['num_classes']
        
        
        
    def forward(self,input_ids=None,attention_mask=None,attention_vals=None,labels=None,device=None):
        batch_size=input_ids.size(0)
        h_embedding = self.embedding(input_ids)
        h_embedding = torch.squeeze(self.dropout_embed(torch.unsqueeze(h_embedding, 0))).view(batch_size,input_ids.shape[1],self.embedsize)
        if(self.seq_model_name=="lstm"):
            _, hidden = self.seq_model(h_embedding)
            hidden=hidden[0]
        else:
            _, hidden = self.seq_model(h_embedding)
            
        if(debug):
            print(hidden.shape)
        hidden = hidden.transpose(0, 1).contiguous().view(batch_size, -1) 
        hidden = self.dropout_fc(hidden)
        hidden = torch.relu(self.linear1(hidden))  #batch x hidden_size
        hidden = self.dropout_fc(hidden)
        logits = self.linear2(hidden)
        if labels is not None:
            loss_funct = torch.nn.CrossEntropyLoss(weight=torch.tensor(self.weights).to(device),reduction='mean')
            loss_logits =  loss_funct(logits.view(-1, self.num_labels), labels.view(-1)) 
            return (loss_logits,logits)  
        return (logits,)
    
    
    
    def init_hidden(self, batch_size):
        return cuda_available(torch.zeros(2, self.batch_size, self.hidden_size))


class CNN_GRU(BiRNN):
    def __init__(self,args,embeddings):
        super().__init__(args,embeddings)
        self.conv1 = nn.Conv1d(self.embedsize,100, 2)
        self.conv2 = nn.Conv1d(self.embedsize,100, 3,padding=1)
        self.conv3 = nn.Conv1d(self.embedsize,100, 4,padding=2)
        self.maxpool1D = nn.MaxPool1d(4, stride=4)
        self.seq_model = nn.GRU(100, 100, bidirectional=False, batch_first=True,dropout=self.drop_hidden)
        self.out = nn.Linear(100, args["num_classes"])
        
    def forward(self,input_ids=None,attention_mask=None,attention_vals=None,labels=None,device=None):
        batch_size=input_ids.size(0)
        h_embedding = self.embedding(input_ids)
        h_embedding = self.dropout_embed(h_embedding)
        new_conv1=self.maxpool1D(self.conv1(h_embedding.permute(0,2,1)))
        new_conv2=self.maxpool1D(self.conv2(h_embedding.permute(0,2,1)))
        new_conv3=self.maxpool1D(self.conv3(h_embedding.permute(0,2,1)))
        concat=self.maxpool1D(torch.cat([new_conv1, new_conv2,new_conv3], dim=2))
        h_seq, _ = self.seq_model(concat.permute(0,2,1))
        global_h_seq=torch.squeeze(global_max_pooling(h_seq, 1, 1)) 
        global_h_seq = self.dropout_fc(global_h_seq)
        output=self.out(global_h_seq)
        if labels is not None:
            loss_funct = torch.nn.CrossEntropyLoss(weight=torch.tensor(self.weights).to(device),reduction='mean')
            loss_logits =  loss_funct(output.view(-1, self.num_labels), labels.view(-1)) 
            return (loss_logits,output)  
        return (output,)
    
        return output


class BiAtt_RNN(BiRNN):
    def __init__(self,args,embeddings,return_att):
        super().__init__(args,embeddings)
        if(args['attention']=='sigmoid'):
             self.seq_attention = Attention_LBSA_sigmoid(self.hidden_size * 2, args['max_length'])
        else:
             self.seq_attention = Attention_LBSA(self.hidden_size * 2, args['max_length'])
        self.linear = nn.Linear(self.hidden_size * 2, args["batch_size"])
        self.relu = nn.ReLU()
        self.out = nn.Linear(args["batch_size"], args["num_classes"])
        self.return_att=False
        self.lam=args['att_lambda']
        self.train_att =args['train_att']
        
        
    def forward(self, input_ids=None,attention_mask=None,attention_vals=None,labels=None,device=None):
        h_embedding = self.embedding(input_ids)
        h_embedding = torch.squeeze(self.dropout_embed(torch.unsqueeze(h_embedding, 0))).view(input_ids.shape[0],input_ids.shape[1],self.embedsize)

        h_seq, _ = self.seq_model(h_embedding)
        if(debug):
            print("output",h_seq.shape)

        h_seq_atten,att = self.seq_attention(h_seq,attention_mask)
        if(debug):
            print("h_seq_atten",h_seq_atten.shape)

        conc=h_seq_atten
        conc=self.dropout_fc(conc)
        conc = self.relu(self.linear(conc))
        conc = self.dropout_fc(conc)
        outputs = self.out(conc)
        outputs=(outputs,)
        
        if labels is not None:
            loss_funct = torch.nn.CrossEntropyLoss(weight=torch.tensor(self.weights).to(device),reduction='mean')
            loss_logits =  loss_funct(outputs[0].view(-1, self.num_labels), labels.view(-1))
            loss= loss_logits
           
            if(self.train_att):
                loss_atts = self.lam*masked_cross_entropy(att,attention_vals,attention_mask)
                loss = loss+loss_atts
            outputs = (loss,) + outputs
       
       
        outputs= outputs+(att,)
        return outputs
