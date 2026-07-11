"""Tiny sample module used to exercise code-file ingestion."""


def fib(n: int) -> int:
    """Return the nth Fibonacci number (iterative)."""
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a


if __name__ == "__main__":
    print([fib(i) for i in range(10)])
