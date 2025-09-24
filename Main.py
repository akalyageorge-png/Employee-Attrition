# ====================== IMPORT PACKAGES ==============

import pandas as pd
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings("ignore")
from sklearn import preprocessing 
import matplotlib.pyplot as plt
import matplotlib.pyplot as plt
import seaborn as sns


# ===-------------------------= INPUT DATA -------------------- 


    
dataframe=pd.read_csv("Employee-Attrition.csv")
    
print("--------------------------------")
print("Data Selection")
print("--------------------------------")
print()
print(dataframe.head(15))    
    
    
    
#-------------------------- PRE PROCESSING --------------------------------
   
   #------ checking missing values --------
   
print("----------------------------------------------------")
print("              Handling Missing values               ")
print("----------------------------------------------------")
print()
print(dataframe.isnull().sum())




res = dataframe.isnull().sum().any()
    
if res == False:
    
    print("--------------------------------------------")
    print("  There is no Missing values in our dataset ")
    print("--------------------------------------------")
    print()    
    

    
else:

    print("--------------------------------------------")
    print(" Missing values is present in our dataset   ")
    print("--------------------------------------------")
    print()    

    
    dataframe = dataframe.fillna(0)
    
    resultt = dataframe.isnull().sum().any()
    
    if resultt == False:
        
        print("--------------------------------------------")
        print(" Data Cleaned !!!   ")
        print("--------------------------------------------")
        print()    
        print(dataframe.isnull().sum())



               
# ---- LABEL ENCODING
        
print("--------------------------------")
print("Before Label Encoding")
print("--------------------------------")   


print(dataframe['Attrition'].head(15))

   
              
   
print("--------------------------------")
print("After Label Encoding")
print("--------------------------------")            
        
label_encoder = preprocessing.LabelEncoder() 

# Automatically detect string columns (categorical columns)
categorical_columns = dataframe.select_dtypes(include=['object']).columns

# Apply LabelEncoder to each categorical column
for column in categorical_columns:
    dataframe[column] = label_encoder.fit_transform(dataframe[column].astype(str))


                    
print(dataframe['Attrition'].head(15))  



# -------------------------- EDA --------------------------------

print("\n----------------------- Exploratory Data Analysis -----------------------\n")

# 1. Attrition distribution
plt.figure(figsize=(6,4))
sns.countplot(x='Attrition', data=dataframe)
plt.title('Attrition Distribution')
plt.xticks([0,1], ['No', 'Yes'])
plt.show()

# 2. Attrition by Department
plt.figure(figsize=(8,5))
sns.countplot(x='Department', hue='Attrition', data=dataframe)
plt.title('Attrition by Department')
plt.legend(title='Attrition', labels=['No', 'Yes'])
plt.show()

# 3. Salary (MonthlyIncome) distribution by Attrition
plt.figure(figsize=(8,5))
sns.boxplot(x='Attrition', y='MonthlyIncome', data=dataframe)
plt.title('Monthly Income vs Attrition')
plt.xticks([0,1], ['No', 'Yes'])
plt.show()

# 4. Job Satisfaction vs Attrition
plt.figure(figsize=(8,5))
sns.countplot(x='JobSatisfaction', hue='Attrition', data=dataframe)
plt.title('Job Satisfaction vs Attrition')
plt.legend(title='Attrition', labels=['No', 'Yes'])
plt.show()

# 5. Correlation heatmap to see relation between variables
plt.figure(figsize=(12,10))
corr = dataframe.corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap='coolwarm', cbar=True)
plt.title('Correlation Heatmap')
plt.show()

# 6. Pairplot for some key features vs Attrition (Optional, can be slow with large datasets)
# sns.pairplot(dataframe, hue='Attrition', vars=['Age', 'MonthlyIncome', 'JobSatisfaction', 'YearsAtCompany'])

# 7. Print correlation of key features with Attrition
print("Correlation of key features with Attrition:")
key_features = ['MonthlyIncome', 'JobSatisfaction', 'Department']
for feature in key_features:
    if feature in dataframe.columns:
        corr_value = dataframe[feature].corr(dataframe['Attrition'])
        print(f"{feature}: {corr_value:.3f}")




# ================= FEATURE ENGINEERING ==================

print("\n----------------------- Feature Engineering -----------------------\n")

# 1. Create Tenure Categories based on 'YearsAtCompany'
def tenure_category(years):
    if years < 2:
        return 'New'
    elif 2 <= years < 5:
        return 'Experienced'
    elif 5 <= years < 10:
        return 'Veteran'
    else:
        return 'Long_Term'

dataframe['TenureCategory'] = dataframe['YearsAtCompany'].apply(tenure_category)

print("Tenure categories created: \n", dataframe['TenureCategory'].value_counts())

# Encode TenureCategory as numeric (Label Encoding)
dataframe['TenureCategory'] = label_encoder.fit_transform(dataframe['TenureCategory'])

# 2. Create a Performance Metric

# Assuming 'PerformanceRating' column exists (adjust if named differently)
if 'PerformanceRating' in dataframe.columns:
    # Normalize PerformanceRating (scale between 0 and 1)
    dataframe['PerformanceRatingNorm'] = (dataframe['PerformanceRating'] - dataframe['PerformanceRating'].min()) / (dataframe['PerformanceRating'].max() - dataframe['PerformanceRating'].min())
    print("PerformanceRating normalized.")

# 3. Create Engagement Score

# Engagement score as mean of JobSatisfaction, EnvironmentSatisfaction, WorkLifeBalance
engagement_features = ['JobSatisfaction', 'EnvironmentSatisfaction', 'WorkLifeBalance']

if all(feature in dataframe.columns for feature in engagement_features):
    dataframe['EngagementScore'] = dataframe[engagement_features].mean(axis=1)
    print("Engagement Score created from:", engagement_features)

# Preview new features
print(dataframe[['TenureCategory', 'PerformanceRatingNorm', 'EngagementScore']].head(10))




# ================== DATA SPLITTING  ====================
    
from sklearn.model_selection import train_test_split

X=dataframe.drop(['Attrition'],axis=1)

y=dataframe['Attrition']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

print("---------------------------------------------")
print("             Data Splitting                  ")
print("---------------------------------------------")

print()

print("Total no of input data   :",dataframe.shape[0])
print("Total no of test data    :",X_test.shape[0])
print("Total no of train data   :",X_train.shape[0])




#-------------------------- CLASSIFICATION  --------------------------------

# ---- RANDOM FOREST

from sklearn.ensemble import RandomForestClassifier
from sklearn import metrics


rf = RandomForestClassifier()

rf.fit(X_train,y_train)

pred_rf = rf.predict(X_test)

acc_rf = metrics.accuracy_score(pred_rf,y_test)*100

error_rf = 100 - acc_rf

print("---------------------------------------------")
print("   Classification - RandomForest Classifier  ")
print("---------------------------------------------")

print()


print("1) Accuracy = ", acc_rf )
print()
print("2) Error Rate = ", error_rf)
print()
print("3) Classification Report =")
print()
print(metrics.classification_report(pred_rf,y_test))




# ---- LOGISTIC REGRESSION

from sklearn.linear_model import LogisticRegression
from sklearn import metrics


lr = LogisticRegression()

lr.fit(X_train,y_train)

pred_lr = lr.predict(X_test)

acc_lr = metrics.accuracy_score(pred_lr,y_test)*100

error_lr = 100 - acc_lr

print("---------------------------------------------------")
print("   Classification - Logistic Regression Classifier  ")
print("----------------------------------------------------")

print()


print("1) Accuracy = ", acc_lr )
print()
print("2) Error Rate = ", error_lr)
print()
print("3) Classification Report =")
print()
print(metrics.classification_report(pred_lr,y_test))




# ---- DECISION TREE

from sklearn.tree import DecisionTreeClassifier

dt = DecisionTreeClassifier()

dt.fit(X_train,y_train)

pred_dt = dt.predict(X_test)

acc_dt = metrics.accuracy_score(pred_dt,y_test)*100

error_dt = 100 - acc_dt

print("---------------------------------------------------")
print("   Classification - Descision Tree Classifier  ")
print("----------------------------------------------------")

print()


print("1) Accuracy = ", acc_dt )
print()
print("2) Error Rate = ", error_dt)
print()
print("3) Classification Report =")
print()
print(metrics.classification_report(pred_dt,y_test))



import pickle
with open('model_rf.pickle', 'wb') as f:
    pickle.dump(rf, f)

