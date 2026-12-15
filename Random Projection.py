import  time
import tracemalloc

from fontTools.misc.cython import returns
from sklearn.datasets import fetch_openml

from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

import matplotlib.pyplot as plt
import numpy as np

def load_MNISTT():
    X, y = fetch_openml('mnist_784', version=1, return_X_y=True, as_frame=False, parser='liac-arff')
    return X, y

def load_MNISTT_learning_test():
    X, y_answer = load_MNISTT()
    X_learning, X_test, y_learning, y_test = train_test_split(X, y_answer, test_size=0.2, random_state=42)
    return X_learning, y_learning, X_test, y_test

def matrix_multiplication(a,b):
    # row_a = a.shape[0]
    # column_b = b.shape[1]
    # zmienianie = a.shape[1]
    # result = np.zeros((row_a, column_b))
    #
    # for i in range(row_a):
    #     for j in range(column_b):
    #         for n in range(zmienianie):
    #             result[i, j] += a[i, n] * b[n, j]

    return a @ b


def random_number():
    number = np.random.choice([-1, 0, 1], size=(784, 10))
    return number


#MNIST Random Projection
X_learning, y_learning, X_test, y_test = load_MNISTT_learning_test()
rand_mat = random_number()

y_learning = y_learning.astype(int)
y_test = y_test.astype(int)

X_random_projection = matrix_multiplication(X_learning,rand_mat)
X_test_RP = matrix_multiplication(X_test,rand_mat)


#Klasyfikator SVM z Random Projection
svm = SVC(kernel='rbf', C=1.0, random_state=42)

start = time.perf_counter() #sprawdzanie czasu
tracemalloc.start() #sprawdzanie pobieranej pamieci

svm.fit(X_random_projection,y_learning)

use_mem1, max_use1 = tracemalloc.get_traced_memory()
time_result_RP = time.perf_counter() - start

#test
y_result_test = svm.predict(X_test_RP)
accuracy_RP = accuracy_score(y_test, y_result_test)


#Klasyfikator bez Random Projection
start = time.perf_counter() #sprawdzanie czasu
tracemalloc.start() #sprawdzanie pobieranej pamieci

svm.fit(X_learning,y_learning)

use_mem2, max_use2 = tracemalloc.get_traced_memory()
time_result = time.perf_counter() - start

#test
y_result_test = svm.predict(X_test)
accuracy = accuracy_score(y_test, y_result_test)

print()
print(f"Random Projection (784D do 200D) - Dokładność nauki: {accuracy_RP*100}% czas terwanie svm: {time_result_RP} s")
print(f" pobór pamięci {use_mem1/1024**2}MB")
print()

print(f"Bez Random Projection - Dokładność nauki: {accuracy*100}% czas terwanie svm: {time_result} s")
print(f" pobór pamięci {use_mem2/1024**2}MB")



#OPIS
# „Aby zmniejszyć rozmiar bazowej macierzy zawierającej dane
# (np. o obrazkach), mnożymy ją przez losową macierz,
# której wektory są do siebie prawie prostopadłe
# (co w wysokich wymiarach dzieje się naturalnie).
# W wyniku otrzymujemy mniejszą macierz,
# gdzie każda nowa liczba stanowi skompresowaną mieszankę wielu
# pikseli z całego obrazu. Mimo zmniejszenia rozmiaru odległości
# między danymi zostają zachowane:
# obrazy podobne przed redukcją nadal będą miały małą różnicę,
# a obrazy zupełnie różne – dużą.”