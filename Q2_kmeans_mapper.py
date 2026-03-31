from mrjob.job import MRJob
import numpy as np


class KMeansMapper(MRJob):

    def configure_args(self):
        super(KMeansMapper, self).configure_args()
        self.add_file_arg('--centroids', help='Path to centroids file')

    def load_args(self, args):
        super(KMeansMapper, self).load_args(args)
        self.centroids = np.loadtxt(self.options.centroids)

    def mapper(self, _, line):
        data_point = np.array([float(x.strip()) for x in line.split(",")])
        distances = np.linalg.norm(self.centroids - data_point, axis=1)
        closest_centroid = np.argmin(distances)
        yield int(closest_centroid), data_point.tolist()

    def reducer(self, key, values):
        points = np.array(list(values))
        new_centroid = np.mean(points, axis=0).tolist()
        yield key, new_centroid


if __name__ == '__main__':
    KMeansMapper.run()
