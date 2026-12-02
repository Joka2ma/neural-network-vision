import numpy as np

def generate_blank():
    """ returns a 8 x 8 NumPy array where every pixel is set to zero"""
    
    return np.zeros((8,8),dtype=int)

def generate_horizontal_line():
    """Returns an 8 x 8 NumPY array where a random row is set to 1
    """
    
    img  = np.zeros((8,8),dtype=int)
    
    row_index = np.random.randint(0,8)
    img[row_index,:] =1
    
    return img