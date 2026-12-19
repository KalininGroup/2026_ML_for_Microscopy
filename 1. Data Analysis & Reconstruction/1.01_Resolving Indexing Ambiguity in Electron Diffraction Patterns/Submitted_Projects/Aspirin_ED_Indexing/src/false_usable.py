"""production rule applied with a wrong cell (decoy2) as 'true' and decoy1 as the competitor -> false-usable count"""
import pickle,json,sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import pipeline
R=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))+'/results'
T=pickle.load(open(R+'/index_true.pkl','rb')); D1=pickle.load(open(R+'/index_decoy.pkl','rb')); D2=pickle.load(open(R+'/index_decoy2.pkl','rb'))
c=lambda A,B:int(sum(bool(pipeline.usable(a,b)) for a,b in zip(A,B)))
o=dict(n=len(T),true_vs_decoy1=c(T,D1),decoy2_vs_decoy1=c(D2,D1),decoy1_vs_decoy2=c(D1,D2),true_vs_decoy2=c(T,D2))
json.dump(o,open(R+'/false_usable.json','w'),indent=1); print(o)
