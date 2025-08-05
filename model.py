import pandas as pd
from sklearn.model_selection import train_test_split
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn import metrics
from sklearn.pipeline import Pipeline
from sklearn.metrics import confusion_matrix
from matplotlib import pyplot as plt
from sklearn.linear_model import PassiveAggressiveClassifier
from sklearn.model_selection import KFold
import itertools
import numpy as numpy
import seaborn as sns
import pickle
df = pd.read_csv("C:/Users/user/fakes/fake_or_real_news.csv")
print(df.head(10))
def create_distribution(datafile):
    return sns.countplot(x='label',data=datafile,palette='hls')
create_distribution(df)

def data_quality_check():
    print("Checking data qualities")
    df.isnull().sum()
    df.info()
    print("check finished")
data_quality_check()
y=df.label
y.head()
df.drop("label",axis=1)
X_train,X_test,y_train,y_test=train_test_split(df['text'],y,test_size=0.33,random_state=53)
X_train.head()
X_test.head()
count_vectorizer=CountVectorizer(stop_words='english')
count_train=count_vectorizer.fit_transform(X_train)
print(count_vectorizer)
print(count_train)
def get_countVectorizer_stats():
    print(count_train.shape)
    print(count_vectorizer.vocabulary_)
get_countVectorizer_stats()
count_test=count_vectorizer.transform(X_test)
tfidf_vectorizer=TfidfVectorizer(stop_words='english',max_df=0.7)
tfidf_train=tfidf_vectorizer.fit_transform(X_train)
def get_tfidf_stats():
    print(tfidf_train.A[:10])
get_tfidf_stats()

tfidf_test=tfidf_vectorizer.transform(X_test)
print(tfidf_vectorizer.get_feature_names_out()[10:])
print(count_vectorizer.get_feature_names_out()[:10])
count_df=pd.DataFrame(count_train.A,columns=count_vectorizer.get_feature_names_out())
tfidf_df=pd.DataFrame(tfidf_train.A,columns=tfidf_vectorizer.get_feature_names_out())
difference=set(count_df.columns)-(set(tfidf_df.columns))
print(difference)

print(count_df.equals(tfidf_df))
print(count_df.head())
print(tfidf_df.head())
def plot_confusion_matrix(cm,classes,normalize=False,title='Confusion matrix',cmap=plt.cm.Blues):
    plt.imshow(cm,interpolation='nearest',cmap=cmap)
    plt.title(title)
    plt.colorbar()
    tick_marks=np.arange(len(classes))
    plt.xticks(tick_marks,classes,rotation=45)
    plt.yticks(tick_marks,classes)
    if normalize:
        cm=cm.astype('float')/cm.sum(axis=1)[:,np.newaxis]
        print("Normalized confusion matrix")
    else:
        print('Confusion matrix, without normalization')
    print(cm)
    thresh=cm.max()/2.
    for i,j in itertools.product(range(cm.shape[0]),range(cm.shape[1])):
        plt.text(j,i,cm[i,j],horizontalalignment="center",color="white" if cm[i,j]>thresh else "black")
    plt.tight_layout()
    plt.ylabel('True label')
    plt.xlabel('Predicted label')   
    
nb_pipleline=Pipeline([('NBTV',TfidfVectorizer()),('nb_clf',MultinomialNB())])
nb_pipleline.fit(X_train,y_train)
predicted_nbt=nb_pipleline.predict(X_test)
score=metrics.accuracy_score(y_test,predicted_nbt)
print(f"Accuracy: {round(score*100,2)}%")
cm=metrics.confusion_matrix(y_test,predicted_nbt,labels=['FAKE','REAL'])
plot_confusion_matrix(cm,classes=['FAKE','REAL'])
print(cm)
nb_pipeline=Pipeline([('NBTV',count_vectorizer),('nb_clf',MultinomialNB())])
nb_pipeline.fit(X_train,y_train)
predicted_nbc=nb_pipeline.predict(X_test)
score=metrics.accuracy_score(y_test,predicted_nbc)
print(f"Accuracy: {round(score*100,2)}%")
cm1=metrics.confusion_matrix(y_test,predicted_nbc,labels=['FAKE','REAL'])
plot_confusion_matrix(cm1,classes=['FAKE','REAL'])
print(cm1)
print(metrics.classification_report(y_test,predicted_nbt))
print(metrics.accuracy_score(y_test,predicted_nbc))
linear_clf=Pipeline([('linear',tfidf_vectorizer),('pa_clf',PassiveAggressiveClassifier(max_iter=50))])
linear_clf.fit(X_train,y_train)
pred=linear_clf.predict(X_test)
score=metrics.accuracy_score(y_test,pred)
print(f"Accuracy: {round(score*100,2)}%")
cm=metrics.confusion_matrix(y_test,pred,labels=['FAKE','REAL'])
plot_confusion_matrix(cm,classes=['FAKE','REAL'])
print(cm)

model_file='final_model.sav'
pickle.dump(linear_clf,open(model_file,'wb'))
import pickle
var=input("Enter the news:")
def detecting_fake_news(var):
    load_model=pickle.load(open(model_file,'rb'))
    result=load_model.predict([var])
    return (print("The given statement is ",result[0]))
if __name__=="__main__":
    detecting_fake_news(var)

