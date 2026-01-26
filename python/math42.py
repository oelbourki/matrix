import math

class Vector:
    def __init__(self, data):
        self.data = list(data)

    def __str__(self):
        return str(self.data)

    def add(self, v):
        if len(self.data) != len(v.data):
            raise ValueError("Vectors must have the same length")
        for i in range(len(self.data)):
            self.data[i] += v.data[i]
        return self

    def sub(self, v):
        if len(self.data) != len(v.data):
            raise ValueError("Vectors must have the same length")
        for i in range(len(self.data)):
            self.data[i] -= v.data[i]
        return self

    def scl(self, a):
        for i in range(len(self.data)):
            self.data[i] *= a
        return self

    def dot(self, v):
        if len(self.data) != len(v.data):
            raise ValueError("Vectors must have the same length for dot product")
        return sum(self.data[i] * v.data[i] for i in range(len(self.data)))

    def norm_1(self):
        return sum(abs(x) for x in self.data)

    def norm(self):
        return math.sqrt(sum(x * x for x in self.data))

    def norm_inf(self):
        return max(abs(x) for x in self.data)

    def to_matrix(self, rows, cols):
        if rows * cols != len(self.data):
            raise ValueError(
                f"Cannot reshape vector of size {len(self.data)} into a matrix with {rows} rows and {cols} columns"
            )
        matrix_data = []
        for i in range(rows):
            matrix_data.append(self.data[i * cols : (i + 1) * cols])
        return Matrix(matrix_data)

    def __eq__(self, other):
        # Compare the values of the two vectors for equality
        if not isinstance(other, Vector):
            return False
        return self.data == other.data


class Matrix:
    def __init__(self, data):
        self.data = [
            list(row) for row in data
        ]  # create a copy so that input data is immutable

    def __str__(self):
        return str(self.data)

    def add(self, other):
        if len(self.data) != len(other.data) or len(self.data[0]) != len(other.data[0]):
            raise ValueError("Matrices must have the same dimensions for addition")
        for i in range(len(self.data)):
            for j in range(len(self.data[0])):
                self.data[i][j] += other.data[i][j]
        return self

    def sub(self, other):
        if len(self.data) != len(other.data) or len(self.data[0]) != len(other.data[0]):
            raise ValueError("Matrices must have the same dimensions for subtraction")
        for i in range(len(self.data)):
            for j in range(len(self.data[0])):
                self.data[i][j] -= other.data[i][j]
        return self

    def scl(self, scalar):
        for i in range(len(self.data)):
            for j in range(len(self.data[0])):
                self.data[i][j] *= scalar
        return self

    def mul_vec(self, vec):
        if len(self.data[0]) != len(vec.data):
            raise ValueError(
                "Matrix column size must match vector length for matrix-vector multiplication"
            )
        result = [0 for _ in range(len(self.data))]
        for i in range(len(self.data)):
            for j in range(len(self.data[0])):
                result[i] += self.data[i][j] * vec.data[j]
        return Vector(result)

    def mul_mat(self, mat):
        if len(self.data[0]) != len(mat.data):
            raise ValueError(
                "Number of columns in the first matrix must match number of rows in the second matrix"
            )
        result = [[0 for _ in range(len(mat.data[0]))] for _ in range(len(self.data))]
        for i in range(len(self.data)):
            for j in range(len(mat.data[0])):
                for k in range(len(mat.data)):
                    result[i][j] += self.data[i][k] * mat.data[k][j]
        return Matrix(result)

    def trace(self):
        if len(self.data) != len(self.data[0]):
            raise ValueError("Matrix must be square for trace")
        return sum(self.data[i][i] for i in range(len(self.data)))

    def transpose(self):
        rows = len(self.data)
        cols = len(self.data[0])
        transposed_data = [[0 for _ in range(rows)] for _ in range(cols)]
        for i in range(rows):
            for j in range(cols):
                transposed_data[j][i] = self.data[i][j]
        return Matrix(transposed_data)

    def row_echelon(self):
        rows = len(self.data)
        cols = len(self.data[0])
        matrix_copy = [list(row) for row in self.data]
        lead = 0
        for r in range(rows):
            if lead >= cols:
                break
            i = r
            while abs(matrix_copy[i][lead]) < 1e-9:
                i += 1
                if i == rows:
                    i = r
                    lead += 1
                    if lead == cols:
                        break
            if lead == cols:
                break
            matrix_copy[r], matrix_copy[i] = matrix_copy[i], matrix_copy[r]
            lv = matrix_copy[r][lead]
            matrix_copy[r] = [mrx / float(lv) for mrx in matrix_copy[r]]
            for i in range(rows):
                if i != r:
                    lv = matrix_copy[i][lead]
                    matrix_copy[i] = [
                        mrx - lv * matrix_copy[r][j]
                        for j, mrx in enumerate(matrix_copy[i])
                    ]
            lead += 1
        for i in range(rows):
            for j in range(cols):
                matrix_copy[i][j] = round(matrix_copy[i][j], 7)
        return Matrix(matrix_copy)

    def determinant(self):
        n = len(self.data)
        if n != len(self.data[0]):
            raise ValueError("Matrix must be square for determinant")
        if n == 1:
            return self.data[0][0]
        if n == 2:
            return self.data[0][0] * self.data[1][1] - self.data[0][1] * self.data[1][0]
        if n == 3:
            return (
                self.data[0][0]
                * (
                    self.data[1][1] * self.data[2][2]
                    - self.data[1][2] * self.data[2][1]
                )
                - self.data[0][1]
                * (
                    self.data[1][0] * self.data[2][2]
                    - self.data[1][2] * self.data[2][0]
                )
                + self.data[0][2]
                * (
                    self.data[1][0] * self.data[2][1]
                    - self.data[1][1] * self.data[2][0]
                )
            )
        if n == 4:
            det = 0
            for c in range(4):
                submatrix = [row[:c] + row[c + 1 :] for row in self.data[1:]]
                sign = 1 if c % 2 == 0 else -1
                det += sign * self.data[0][c] * Matrix(submatrix).determinant()
            return det
        raise ValueError("Determinant is only implemented for matrices up to size 4x4")

    def inverse(self):
        n = len(self.data)
        rows = len(self.data)
        cols = len(self.data[0])
        if n != len(self.data[0]):
            raise ValueError("Matrix must be square for inverse")
        det = self.determinant()
        if abs(det) < 1e-9:
            raise ValueError("Matrix is singular, cannot calculate inverse")
        if n == 2:
            res = Matrix(
                [
                    [self.data[1][1] / det, -self.data[0][1] / det],
                    [-self.data[1][0] / det, self.data[0][0] / det],
                ]
            )
        else:
            # Calculate the adjugate matrix
            adj = [[0 for _ in range(n)] for _ in range(n)]
            for i in range(n):
                for j in range(n):
                    submatrix = [
                        row[:j] + row[j + 1 :]
                        for k, row in enumerate(self.data)
                        if k != i
                    ]
                    sign = 1 if (i + j) % 2 == 0 else -1
                    adj[j][i] = (sign * Matrix(submatrix).determinant()) / det
            res = Matrix(adj)
        for i in range(rows):
            for j in range(cols):
                res.data[i][j] = round(res.data[i][j], 9)
        return res

    def rank(self):
        rows = len(self.data)
        cols = len(self.data[0])
        reduced_matrix = self.row_echelon()
        rank = 0
        for row in reduced_matrix.data:
            if any(abs(x) > 1e-9 for x in row):
                rank += 1
        return rank

    def __eq__(self, other):
        # Compare the values of the two vectors for equality
        if not isinstance(other, Matrix):
            return False
        return self.data == other.data


def angle_cos(u, v):
    if len(u.data) != len(v.data):
        raise ValueError("Vectors must have the same dimension.")

    dot_product = u.dot(v)
    norm_u = u.norm()
    norm_v = v.norm()

    if norm_u == 0 or norm_v == 0:
        raise ValueError("Undefined behavior for zero vectors.")

    return round(dot_product / (norm_u * norm_v), 9)

def linear_combination(u, coefs):
    if len(u) != len(coefs):
        raise ValueError("Vectors and coefficientsmust have the same length")
    if not u:
        return Vector([])
    result = Vector([0 for _ in range(len(u[0].data))])
    for i, vec in enumerate(u):
        tmp = Vector(vec.data)
        tmp.scl(coefs[i])
        result.add(tmp)
    return result


def lerp(u, v, t):
    if isinstance(u, (int, float)):
        return u + t * (v - u)
    elif isinstance(u, Vector):
        result = []
        for i in range(len(u.data)):
            result.append(u.data[i] + t * (v.data[i] - u.data[i]))
        return Vector(result)
    elif isinstance(u, Matrix):
        rows = len(u.data)
        cols = len(u.data[0])
        result = [[0.0 for _ in range(cols)] for _ in range(rows)]
        for i in range(rows):
            for j in range(cols):
                result[i][j] = u.data[i][j] + t * (v.data[i][j] - u.data[i][j])
        return Matrix(result)
    else:
        raise TypeError("Lerp is not supported for that type")


def cross_product(u, v):
    if len(u.data) != 3 or len(v.data) != 3:
        raise ValueError("Cross product is only defined for 3D vectors")
    result = [0, 0, 0]
    result[0] = u.data[1] * v.data[2] - u.data[2] * v.data[1]
    result[1] = u.data[2] * v.data[0] - u.data[0] * v.data[2]
    result[2] = u.data[0] * v.data[1] - u.data[1] * v.data[0]
    return Vector(result)


