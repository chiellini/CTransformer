from multiprocessing import Process, Queue

def f(q,para):
    q.put([para])

if __name__ == '__main__':
    q1 = Queue()
    p1 = Process(target=f, args=(q1,'holy'))
    p1.start()
    # print(q.get())    # prints "[42, None, 'hello']"
    q2 = Queue()

    p2 = Process(target=f, args=(q2,'shit'))
    p2.start()



    p1.join()
    p2.join()

    print(q1.get())  # prints "[42, None, 'hello']"
    print(q2.get())  # prints "[42, None, 'hello']"

