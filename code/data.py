import numpy as np, pandas as pd
D='/tmp/hrdata/'
def load_ibm():
    df=pd.read_csv(D+'dba0f4e5-archive/WA_Fn-UseC_-HR-Employee-Attrition.csv')
    y=(df.pop('Attrition')=='Yes').astype(int).values
    df=df.drop(columns=['EmployeeCount','Over18','StandardHours','EmployeeNumber'])
    sens={'gender':(df['Gender']=='Female').map({True:'Female',False:'Male'}).values,
          'age':np.where(df['Age']<35,'<35','>=35')}
    return df,y,sens
def load_jobchange():
    df=pd.read_csv(D+'dedb4f11-archive__1_/aug_train.csv')
    y=df.pop('target').astype(int).values
    df=df.drop(columns=['enrollee_id','city'])
    exp=df['experience'].replace({'>20':'21','<1':'0'}).astype(float)
    df['experience']=exp
    lnj=df['last_new_job'].replace({'>4':'5','never':'0'}).astype(float)
    df['last_new_job']=lnj
    g=df['gender'].fillna('Unknown')
    sens={'gender':np.where(g=='Male','Male',np.where(g=='Female','Female','Other/Unknown'))}
    return df,y,sens
def load_hrd():
    df=pd.read_csv(D+'b5f7bec3-archive__3_/HRDataset_v14.csv')
    y=df.pop('Termd').astype(int).values
    dob=pd.to_datetime(df['DOB'],format='%m/%d/%y')
    dob=dob.where(dob.dt.year<2005, dob-pd.DateOffset(years=100))
    df['Age']=(pd.Timestamp('2019-01-01')-dob).dt.days/365.25
    drop=['Employee_Name','EmpID','DateofTermination','TermReason','EmploymentStatus','EmpStatusID',
          'DateofHire','LastPerformanceReview_Date','DOB','ManagerName','ManagerID','Zip','State',
          'MarriedID','MaritalStatusID','GenderID','DeptID','PerfScoreID','PositionID']
    df=df.drop(columns=drop)
    df['Position']=df['Position'].str.strip(); df['Department']=df['Department'].str.strip()
    sens={'gender':np.where(df['Sex'].str.strip()=='F','Female','Male'),
          'age':np.where(df['Age']<35,'<35','>=35')}
    return df,y,sens
LOADERS={'IBM':load_ibm,'JobChange':load_jobchange,'HRD':load_hrd}
# concept mapping for cross-dataset comparison (RQ3)
CONCEPTS={
 'IBM':{'Compensation':['MonthlyIncome','DailyRate','HourlyRate','MonthlyRate','PercentSalaryHike','StockOptionLevel'],
        'Tenure & career':['YearsAtCompany','YearsInCurrentRole','YearsSinceLastPromotion','YearsWithCurrManager','TotalWorkingYears','NumCompaniesWorked','JobLevel'],
        'Workload':['OverTime','BusinessTravel','DistanceFromHome','WorkLifeBalance'],
        'Satisfaction & engagement':['EnvironmentSatisfaction','JobSatisfaction','RelationshipSatisfaction','JobInvolvement','PerformanceRating'],
        'Training & education':['TrainingTimesLastYear','Education','EducationField'],
        'Demographics':['Age','Gender','MaritalStatus'],
        'Organisational unit/role':['Department','JobRole']},
 'JobChange':{'Compensation':[],
        'Tenure & career':['experience','last_new_job','relevent_experience'],
        'Workload':[],
        'Satisfaction & engagement':[],
        'Training & education':['training_hours','education_level','major_discipline','enrolled_university'],
        'Demographics':['gender'],
        'Organisational unit/role':['company_size','company_type','city_development_index']},
 'HRD':{'Compensation':['Salary'],
        'Tenure & career':['SpecialProjectsCount'],
        'Workload':['DaysLateLast30','Absences'],
        'Satisfaction & engagement':['EngagementSurvey','EmpSatisfaction','PerformanceScore'],
        'Training & education':[],
        'Demographics':['Age','Sex','MaritalDesc','CitizenDesc','HispanicLatino','RaceDesc'],
        'Organisational unit/role':['Position','Department','RecruitmentSource','FromDiversityJobFairID']}}
