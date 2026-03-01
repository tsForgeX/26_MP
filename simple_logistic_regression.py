import numpy as np

x_data = np.array([2,4,6,8,10,12,14,16,18,20]).reshape(10,1)
t_data = np.array([0,0,0,0,0,0,1,1,1,1]).reshape(10,1)

W = np.random.rand(1,1)
b = np.random.rand(1)

print(f'W = {W}, W.shape = {W.shape}, b = {b}, b.shape = {b.shape}')

def sigmoid(x):
    return 1 / (1+np.exp(-x))

def loss_func(x,t):
    delta = 1e-7 # 로그 무한대 발상 방지
    
    z = np.dot(x,W) + b
    y = sigmoid(z)
    
    # cross-entropy
    return -np.sum(t*np.log(y+delta)+(1-t)*np.log((1-y)+delta))
    # EMS를 사용하지 못하는 이유
    # dL / dW= (dL/dy) × (dy/dz) × (dz/dW)
    # dL / dW ​= 2(y−t) × sigmoid′(z) * x
    
    # Cross-Entropy는 미분시 sigmoid′(z) = dy/dz=y(1−y) 가 사라짐
    # dL / dy = (y−t) / [y(1−y)]
    # dy / dz=  y * (1−y)
    # dL / dz = (dL/dy) × (dy/dz) = y-t

# 수치미분
def numerical_derivative(f,x):
    delta_x = 1e-4
    grad = np.zeros_like(x) # x와 “같은 모양(shape)”을 가지는 0으로 채워진 배열을 만든다
    it = np.nditer(x,flags=['multi_index'], op_flags=['readwrite'])
    
    while not it.finished:
        idx = it.multi_index
        
        tmp_val = x[idx]
        x[idx] = float(tmp_val) + delta_x
        fx1 = f(x) # f(x+delta_x)
        
        x[idx] = tmp_val - delta_x
        fx2 = f(x) # f(x-delta_x)
        grad[idx] = (fx1 - fx2) / (2*delta_x)
        
        x[idx] = tmp_val
        it.iternext()
        
    return grad


# utility 함수
def error_val(x,t):
    delta = 1e-7 # 로그 무한대 발상 방지
    
    z = np.dot(x,W) + b
    y = sigmoid(z)
    
    # cross-entropy
    return -np.sum(t*np.log(y+delta)+(1-t)*np.log((1-y)+delta))
    

def predict(x):
    
    z = np.dot(x,W)+b
    y = sigmoid(z)
    
    if y>0.5:
        result = 1 # True
    else:
        result = 0 # False
        
    return y, result

learning_rate = 1e-2

f = lambda x : loss_func(x_data, t_data)

print(f'Initial error value = {error_val(x_data, t_data)}, Initial W = {W}, b = {b}')

for step in range(10001):
    
    W -= learning_rate * numerical_derivative(f,W)
    b -= learning_rate * numerical_derivative(f,b)
    
    if(step%400==0):
        print(f'step = {step}, error value = {error_val(x_data, t_data)}, W = {W}, b = {b}')
      
x, y = predict(13)  
print(f'확률 = {x}, 결과 = {y}')


