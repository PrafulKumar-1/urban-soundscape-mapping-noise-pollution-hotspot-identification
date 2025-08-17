import pandas as pd
import geopandas
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import griddata
from sklearn.cluster import DBSCAN
from shapely.geometry import Point

# Generate synthetic data
np.random.seed(42)
num_points = 100
data = {
    'latitude': np.random.uniform(34.0, 34.1, num_points),
    'longitude': np.random.uniform(-118.3, -118.2, num_points),
    'sound_level': np.random.normal(60, 10, num_points)  # Average 60 dB, std dev 10
}

# Create a Pandas DataFrame
df = pd.DataFrame(data)

# Simulate some hotspots by adding higher noise levels to specific locations
hotspot_indices = np.random.choice(df.index, size=10, replace=False)
df.loc[hotspot_indices, 'sound_level'] = df.loc[hotspot_indices, 'sound_level'] + 30

# Convert DataFrame to GeoDataFrame
geometry = [Point(xy) for xy in zip(df['longitude'], df['latitude'])]
gdf = geopandas.GeoDataFrame(df, geometry=geometry, crs="EPSG:4326")

# Interpolate sound levels to create a heatmap
grid_x, grid_y = np.mgrid[df['longitude'].min():df['longitude'].max():100j, df['latitude'].min():df['latitude'].max():100j]
points = df['longitude'], df['latitude']
values = df['sound_level']
grid_z = griddata(points, values, (grid_x, grid_y), method='linear')

# Identify noise pollution hotspots using DBSCAN clustering
coords = df[['latitude', 'longitude']].values
dbscan = DBSCAN(eps=0.005, min_samples=5)  # Adjust eps and min_samples as needed
dbscan.fit(coords)
df['cluster'] = dbscan.labels_

# Visualize the results
fig, ax = plt.subplots(figsize=(10, 8))

# Plot the interpolated heatmap
im = ax.imshow(grid_z.T, extent=(df['longitude'].min(), df['longitude'].max(), df['latitude'].min(), df['latitude'].max()), origin='lower', cmap='viridis', alpha=0.7)
cbar = fig.colorbar(im, ax=ax, label='Sound Level (dB)')

# Plot the original data points with cluster labels
scatter = ax.scatter(df['longitude'], df['latitude'], c=df['cluster'], cmap='rainbow', s=50, label='Sound Level Measurements')

# Add labels and title
ax.set_xlabel('Longitude')
ax.set_ylabel('Latitude')
ax.set_title('Urban Noise Pollution Hotspot Identification')

# Add legend
legend1 = ax.legend(*scatter.legend_elements(), loc="upper right", title="Clusters")
ax.add_artist(legend1)

# Show the plot
plt.show()