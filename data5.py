import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import seaborn as sns
import matplotlib.pyplot as plt
data = pd.read_csv(r"Mall_Customers.csv")
print(data.isnull().sum()) 
data.head()
print(data.info())
print(data.describe())

X = data[['Annual Income (k$)', 'Spending Score (1-100)']]

wcss = []

for i in range(1, 11):
    kmeans = KMeans(n_clusters=i, init='k-means++', n_init=10, random_state=42)
    kmeans.fit(X)
    wcss.append(kmeans.inertia_)


plt.figure(figsize=(8,5))
plt.plot(range(1, 11), wcss, marker='o')
plt.title('Elbow Method For Optimal k')
plt.xlabel('Number of clusters')
plt.ylabel('WCSS')
plt.show()

Kmeans=KMeans(n_clusters=5,init='k-means++',random_state=0)
y=Kmeans.fit_predict(X)
print(y)
cluster=0,1,2,3,4
plt.figures(figsize=(8,8))
plt.scatter(X[y==0,0],X[y==0,1],s=50,c='blue',label='cluster 1')
plt.scatter(X[y==1,0],X[y==1,1],s=50,c='green',label='cluster 2')
plt.scatter(X[y==2,0],X[y==2,1],s=50,c='red',label='cluster 3')
plt.scatter(X[y==3,0],X[y==3,1],s=50,c='black',label='cluster 4')
plt.scatter(X[y==4,0],X[y==4,1],s=50,c='grey',label='cluster 5')

plt.scatter(kmeans.cluster_centers_[:,0],kmeans.cluster_centers_[:,1],s=100,c='red',label='centroids')
plt.title('Super appus')
plt.xlabel('Annual Income')
plt.show()






 