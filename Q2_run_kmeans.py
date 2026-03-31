import numpy as np
import subprocess
import os
import time


def run_kmeans(data_file, initial_centroids, max_iterations=15):
    centroids_file = 'centroids.txt'
    np.savetxt(centroids_file, initial_centroids)

    start_time = time.time()

    for i in range(max_iterations):
        job_output = 'output_{}'.format(i)

        subprocess.run([
            'python', 'Q2_kmeans_mapper.py', data_file,
            '--centroids', centroids_file,
            '--output', job_output
        ])

        output_file = os.path.join(job_output, 'part-00000')
        if not os.path.exists(output_file):
            with open(output_file, 'w') as f:
                pass

        new_centroids = []
        with open(os.path.join(job_output, 'part-00000')) as f:
            for line in f:
                _, centroid = line.strip().split('\t')
                new_centroids.append(np.fromstring(centroid[1:-1], sep=','))

        new_centroids = np.array(new_centroids)
        if new_centroids.shape != initial_centroids.shape:
            initial_centroids = np.random.rand(initial_centroids.shape[0], initial_centroids.shape[1])
            np.savetxt(centroids_file, initial_centroids)
            continue

        if np.allclose(initial_centroids, new_centroids, atol=1e-5):
            print(f'Converged after {i + 1} iterations.')
            break

        initial_centroids = new_centroids
        np.savetxt(centroids_file, initial_centroids)
        subprocess.run(['rm', '-r', job_output])

    end_time = time.time()
    duration = end_time - start_time

    return initial_centroids, i+1,  duration


# Initial centroids
k_values = [5, 8]
data_file = 'data_points.txt'

for k in k_values:
    initial_centroids = np.random.rand(k, 2)  # Adjust dimensions as needed
    centroids, iterations, duration = run_kmeans(data_file, initial_centroids)
    print(f'Final centroids for k={k}: {centroids}')
    print(f'Number of iterations for k={k}: {iterations}')
    print(f'Time taken for k={k}: {duration:.2f} seconds')
