func test():
    for i in 10:
        var j = 10
        break
        # This will never be run due to the `break` statement above.
        print(i, j)
