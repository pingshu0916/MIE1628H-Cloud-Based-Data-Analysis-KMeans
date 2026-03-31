import sys
from mrjob.job import MRJob


class LineCount(MRJob):

    def mapper(self, _, line):
        yield "line_count", 1

    def reducer(self, key, value):
        yield key, sum(value)


if __name__ == "__main__":
    LineCount.run()
