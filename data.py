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

def generate_image_dataset(samples_per_class=100):
    """
    Generates flattened 8x8 training images and corresponding labels.
    Labels:
        0 = blank
        1 = horizontal_line
    """
    
    genarators = [generate_blank,
                  generate_horizontal_line
                  
                
                
    ]
    
    X = []
    y = []
    
    for label, genator in enumerate(genarators):
        for _ in range(samples_per_class):
            img = genator().flatten()
            X.append(img)
            y.append(label)
            
    return np.array(X),np.array(y)