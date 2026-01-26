import math
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from math42 import Vector, Matrix, angle_cos, linear_combination, lerp, cross_product

class Color:
    RESET = "\033[0m"
    RED = "\033[91m"
    GREEN = "\033[92m"
    YELLOW = "\033[93m"


def assert_equal(actual, expected, test_name):
    if isinstance(actual, float) and isinstance(expected, float):
        if abs(actual - expected) < 1e-9:
            print(
                f"{Color.GREEN}PASS:{Color.RESET} {test_name}: Actual {actual} is close to expected {expected}"
            )
            return True
        else:
            print(
                f"{Color.RED}FAIL:{Color.RESET} {test_name}: Actual {actual} is not equal to expected {expected}"
            )
            return False
    elif type(actual) is type(expected) and actual == expected:
        print(
            f"{Color.GREEN}PASS:{Color.RESET} {test_name}: Actual {actual} is equal to expected {expected}"
        )
        return True
    else:
        print(
            f"{Color.RED}FAIL:{Color.RESET} {test_name}: Actual {actual} is not equal to expected {expected}"
        )
        return False

# Test Execution with Verbose Output
def run_tests():
    test_results = []
    print(f"{Color.YELLOW}Running tests...{Color.RESET}\n")

    # Exercise 00 - Add, Subtract and Scale
    test_results.append(
        assert_equal(
            Vector([2.0, 3.0]).add(Vector([5.0, 7.0])),
            Vector([7.0, 10.0]),
            "Vector add",
        )
    )

    test_results.append(
        assert_equal(
            Vector([2.0, 3.0]).sub(Vector([5.0, 7.0])),
            Vector([-3.0, -4.0]),
            "Vector sub",
        )
    )

    test_results.append(
        assert_equal(Vector([2.0, 3.0]).scl(2.0), Vector([4.0, 6.0]), "Vector scl")
    )

    test_results.append(
        assert_equal(
            Matrix([[1.0, 2.0], [3.0, 4.0]]).add(Matrix([[7.0, 4.0], [-2.0, 2.0]])),
            Matrix([[8.0, 6.0], [1.0, 6.0]]),
            "Matrix add",
        )
    )

    test_results.append(
        assert_equal(
            Matrix([[1.0, 2.0], [3.0, 4.0]]).sub(Matrix([[7.0, 4.0], [-2.0, 2.0]])),
            Matrix([[-6.0, -2.0], [5.0, 2.0]]),
            "Matrix sub",
        )
    )

    test_results.append(
        assert_equal(
            Matrix([[1.0, 2.0], [3.0, 4.0]]).scl(2.0),
            Matrix([[2.0, 4.0], [6.0, 8.0]]),
            "Matrix scl",
        )
    )

    # Exercise 01 - Linear Combination
    e1 = Vector([1.0, 0.0, 0.0])
    e2 = Vector([0.0, 1.0, 0.0])
    e3 = Vector([0.0, 0.0, 1.0])
    v1 = Vector([1.0, 2.0, 3.0])
    v2 = Vector([0.0, 10.0, -100.0])
    test_results.append(
        assert_equal(
            linear_combination([e1, e2, e3], [10.0, -2.0, 0.5]),
            Vector([10.0, -2.0, 0.5]),
            "Linear Combination 1",
        )
    )
    test_results.append(
        assert_equal(
            linear_combination([v1, v2], [10.0, -2.0]),
            Vector([10.0, 0.0, 230.0]),
            "Linear Combination 2",
        )
    )

    # Exercise 02 - Linear Interpolation
    test_results.append(assert_equal(lerp(0.0, 1.0, 0.0), 0.0, "Lerp 1"))
    test_results.append(assert_equal(lerp(0.0, 1.0, 1.0), 1.0, "Lerp 2"))
    test_results.append(assert_equal(lerp(0.0, 1.0, 0.5), 0.5, "Lerp 3"))
    test_results.append(assert_equal(lerp(21.0, 42.0, 0.3), 27.3, "Lerp 4"))
    test_results.append(
        assert_equal(
            lerp(Vector([2.0, 1.0]), Vector([4.0, 2.0]), 0.3),
            Vector([2.6, 1.3]),
            "Lerp 5",
        )
    )
    test_results.append(
        assert_equal(
            lerp(
                Matrix([[2.0, 1.0], [3.0, 4.0]]),
                Matrix([[20.0, 10.0], [30.0, 40.0]]),
                0.5,
            ),
            Matrix([[11.0, 5.5], [16.5, 22.0]]),
            "Lerp 6",
        )
    )

    # Exercise 03 - Dot Product
    u = Vector([0.0, 0.0])
    v = Vector([1.0, 1.0])
    test_results.append(assert_equal(u.dot(v), 0.0, "Dot Product 1"))

    u = Vector([1.0, 1.0])
    v = Vector([1.0, 1.0])
    test_results.append(assert_equal(u.dot(v), 2.0, "Dot Product 2"))

    u = Vector([-1.0, 6.0])
    v = Vector([3.0, 2.0])
    test_results.append(assert_equal(u.dot(v), 9.0, "Dot Product 3"))

    # Exercise 04 - Norm
    u = Vector([0.0, 0.0, 0.0])
    test_results.append(assert_equal(u.norm_1(), 0.0, "Norm 1"))
    test_results.append(assert_equal(u.norm(), 0.0, "Norm 2"))
    test_results.append(assert_equal(u.norm_inf(), 0.0, "Norm 3"))

    u = Vector([1.0, 2.0, 3.0])
    test_results.append(assert_equal(u.norm_1(), 6.0, "Norm 4"))
    test_results.append(assert_equal(u.norm(), 3.7416573867739413, "Norm 5"))
    test_results.append(assert_equal(u.norm_inf(), 3.0, "Norm 6"))

    u = Vector([-1.0, -2.0])
    test_results.append(assert_equal(u.norm_1(), 3.0, "Norm 7"))
    test_results.append(assert_equal(u.norm(), 2.23606797749979, "Norm 8"))
    test_results.append(assert_equal(u.norm_inf(), 2.0, "Norm 9"))

    # Exercise 05 - Cosine
    u = Vector([1.0, 0.0])
    v = Vector([1.0, 0.0])
    test_results.append(assert_equal(angle_cos(u, v), 1.0, "Cosine 1"))

    u = Vector([1.0, 0.0])
    v = Vector([0.0, 1.0])
    test_results.append(assert_equal(angle_cos(u, v), 0.0, "Cosine 2"))

    u = Vector([-1.0, 1.0])
    v = Vector([1.0, -1.0])
    test_results.append(assert_equal(angle_cos(u, v), -1.0, "Cosine 3"))

    u = Vector([2.0, 1.0])
    v = Vector([4.0, 2.0])
    test_results.append(assert_equal(angle_cos(u, v), 1.0, "Cosine 4"))

    u = Vector([1.0, 2.0, 3.0])
    v = Vector([4.0, 5.0, 6.0])
    test_results.append(assert_equal(angle_cos(u, v), 0.9746318461970762, "Cosine 5"))

    # Exercise 06 - Cross Product
    u = Vector([0.0, 0.0, 1.0])
    v = Vector([1.0, 0.0, 0.0])
    test_results.append(
        assert_equal(cross_product(u, v), Vector([0.0, 1.0, 0.0]), "Cross Product 1")
    )

    u = Vector([1.0, 2.0, 3.0])
    v = Vector([4.0, 5.0, 6.0])
    test_results.append(
        assert_equal(cross_product(u, v), Vector([-3.0, 6.0, -3.0]), "Cross Product 2")
    )

    u = Vector([4.0, 2.0, -3.0])
    v = Vector([-2.0, -5.0, 16.0])
    test_results.append(
        assert_equal(
            cross_product(u, v), Vector([17.0, -58.0, -16.0]), "Cross Product 3"
        )
    )

    # Exercise 07 - Linear Map, Matrix Multiplication
    u = Matrix([[1.0, 0.0], [0.0, 1.0]])
    v = Vector([4.0, 2.0])
    test_results.append(
        assert_equal(u.mul_vec(v), Vector([4.0, 2.0]), "Matrix Mul Vec 1")
    )

    u = Matrix([[2.0, 0.0], [0.0, 2.0]])
    v = Vector([4.0, 2.0])
    test_results.append(
        assert_equal(u.mul_vec(v), Vector([8.0, 4.0]), "Matrix Mul Vec 2")
    )

    u = Matrix([[2.0, -2.0], [-2.0, 2.0]])
    v = Vector([4.0, 2.0])
    test_results.append(
        assert_equal(u.mul_vec(v), Vector([4.0, -4.0]), "Matrix Mul Vec 3")
    )

    u = Matrix([[1.0, 0.0], [0.0, 1.0]])
    v = Matrix([[1.0, 0.0], [0.0, 1.0]])
    test_results.append(
        assert_equal(u.mul_mat(v), Matrix([[1.0, 0.0], [0.0, 1.0]]), "Matrix Mul Mat 1")
    )

    u = Matrix([[1.0, 0.0], [0.0, 1.0]])
    v = Matrix([[2.0, 1.0], [4.0, 2.0]])
    test_results.append(
        assert_equal(u.mul_mat(v), Matrix([[2.0, 1.0], [4.0, 2.0]]), "Matrix Mul Mat 2")
    )

    u = Matrix([[3.0, -5.0], [6.0, 8.0]])
    v = Matrix([[2.0, 1.0], [4.0, 2.0]])
    test_results.append(
        assert_equal(
            u.mul_mat(v), Matrix([[-14.0, -7.0], [44.0, 22.0]]), "Matrix Mul Mat 3"
        )
    )

    # Exercise 08 - Trace
    u = Matrix([[1.0, 0.0], [0.0, 1.0]])
    test_results.append(assert_equal(u.trace(), 2.0, "Trace 1"))

    u = Matrix([[2.0, -5.0, 0.0], [4.0, 3.0, 7.0], [-2.0, 3.0, 4.0]])
    test_results.append(assert_equal(u.trace(), 9.0, "Trace 2"))

    u = Matrix([[-2.0, -8.0, 4.0], [1.0, -23.0, 4.0], [0.0, 6.0, 4.0]])
    test_results.append(assert_equal(u.trace(), -21.0, "Trace 3"))

    # Exercise 09 - Transpose
    u = Matrix([[1, 2], [3, 4]])
    test_results.append(
        assert_equal(u.transpose(), Matrix([[1, 3], [2, 4]]), "Transpose 1")
    )

    # Exercise 10 - Row-Echelon Form
    u = Matrix([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    test_results.append(
        assert_equal(
            u.row_echelon(),
            Matrix([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
            "Row Echelon 1",
        )
    )

    u = Matrix([[1.0, 2.0], [3.0, 4.0]])
    test_results.append(
        assert_equal(u.row_echelon(), Matrix([[1.0, 0.0], [0.0, 1.0]]), "Row Echelon 2")
    )

    u = Matrix([[1.0, 2.0], [2.0, 4.0]])
    test_results.append(
        assert_equal(u.row_echelon(), Matrix([[1.0, 2.0], [0.0, 0.0]]), "Row Echelon 3")
    )

    u = Matrix(
        [
            [8.0, 5.0, -2.0, 4.0, 28.0],
            [4.0, 2.5, 20.0, 4.0, -4.0],
            [8.0, 5.0, 1.0, 4.0, 17.0],
        ]
    )
    test_results.append(
        assert_equal(
            u.row_echelon(),
            Matrix(
                [
                    [1.0, 0.625, 0.0, 0.0,-12.1666667],
                    [0.0, 0.0, 1.0, 0.0,-3.6666667],
                    [0.0, 0.0, 0.0, 1.0, 29.5 ],
                ]
            ),
            "Row Echelon 4",
        )
    )

    # Exercise 11 - Determinant
    u = Matrix([[1.0, -1.0], [-1.0, 1.0]])
    test_results.append(assert_equal(u.determinant(), 0.0, "Determinant 1"))

    u = Matrix([[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]])
    test_results.append(assert_equal(u.determinant(), 8.0, "Determinant 2"))

    u = Matrix([[8.0, 5.0, -2.0], [4.0, 7.0, 20.0], [7.0, 6.0, 1.0]])
    test_results.append(assert_equal(u.determinant(), -174.0, "Determinant 3"))

    u = Matrix(
        [
            [8.0, 5.0, -2.0, 4.0],
            [4.0, 2.5, 20.0, 4.0],
            [8.0, 5.0, 1.0, 4.0],
            [28.0, -4.0, 17.0, 1.0],
        ]
    )
    test_results.append(assert_equal(u.determinant(), 1032.0, "Determinant 4"))

    # Exercise 12 - Inverse
    u = Matrix([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    test_results.append(
        assert_equal(
            u.inverse(),
            Matrix([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
            "Inverse 1",
        )
    )

    u = Matrix([[2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 2.0]])
    test_results.append(
        assert_equal(
            u.inverse(),
            Matrix([[0.5, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 0.5]]),
            "Inverse 2",
        )
    )

    u = Matrix([[8.0, 5.0, -2.0], [4.0, 7.0, 20.0], [7.0, 6.0, 1.0]])
    test_results.append(
        assert_equal(
            u.inverse(),
            Matrix(
                [
                    [0.649425287, 0.097701149,-0.655172414],
                    [-0.781609195,-0.126436782, 0.965517241],
                    [0.143678161, 0.074712644,-0.206896552],
                ]
            ),
            "Inverse 3",
        )
    )

    # Exercise 13 - Rank
    u = Matrix([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    test_results.append(assert_equal(u.rank(), 3, "Rank 1"))

    u = Matrix([[1.0, 2.0, 0.0, 0.0], [2.0, 4.0, 0.0, 0.0], [-1.0, 2.0, 1.0, 1.0]])
    test_results.append(assert_equal(u.rank(), 2, "Rank 2"))

    u = Matrix([[8.0, 5.0, -2.0], [4.0, 7.0, 20.0], [7.0, 6.0, 1.0], [21.0, 18.0, 7.0]])
    test_results.append(assert_equal(u.rank(), 3, "Rank 3"))

    # Test Summary
    print(f"\n{Color.YELLOW}Test Summary:{Color.RESET}")
    total_tests = len(test_results)
    passed_tests = sum(test_results)
    failed_tests = total_tests - passed_tests
    print(f"Total Tests: {total_tests}")
    print(f"{Color.GREEN}Passed Tests: {passed_tests}{Color.RESET}")
    print(f"{Color.RED}Failed Tests: {failed_tests}{Color.RESET}")
    if failed_tests > 0:
        print(f"{Color.RED}Tests failed{Color.RESET}")
        exit(1)
    else:
        print(f"{Color.GREEN}All tests passed{Color.RESET}")


# Entry point
if __name__ == "__main__":
    run_tests()
