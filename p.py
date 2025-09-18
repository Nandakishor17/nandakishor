import pandas as pd
# s=pd.Series([1,2,3,4])
# print(s)

data = { "name":["alice","aman","ajay",None],"age":[11,22,34,22]}
df =pd.DataFrame(data)
print(df.head(1))
print(df.head(3))
print(df.tail(2))
print(df.tail())
df.info()
df.describe()
print(df.columns)
print(df.shape)
df.iloc[1,0]
print(df.isnull())
df.dropna()
print(df)
df.fillna(0)
df['age'].fillna(of)