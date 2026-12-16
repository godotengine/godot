func test():
    for i in 10:
        var j = 10
        continue
        # This will never be run due to the `continue` statement above.
        print(i, j)
