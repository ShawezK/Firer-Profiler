# -*- coding: utf-8 -*-
"""
Created on Thu Aug  6 03:38:40 2020

@author: Shz
"""
# Save augmented images to file
from keras.datasets import mnist
from keras.preprocessing.image import ImageDataGenerator
from matplotlib import pyplot
import os
# load data
train_dir = 'inputs/Dataset_final/Train/'
test_dir = 'inputs/Dataset_final/Test/'

# reshape to be [samples][width][height][channels]

# convert from int to float
# define data preparation
datagen = ImageDataGenerator(featurewise_center = True,featurewise_std_normalization = True,zca_whitening= True, rotation_range= 30, brightness_range= None,horizontal_flip=True,vertical_flip=True)
# fit parameters from data

# configure batch size and retrieve one batch of images

save_train_aug = os.path.join(train_dir, 'aug_images')
save_test_aug = os.path.join(test_dir, 'aug_images')
os.mkdir(save_train_aug)
os.mkdir(save_test_aug)

train_it = datagen.flow_from_directory(train_dir,batch_size=64,target_size = (20,20),save_to_dir=save_train_aug, save_prefix='aug', save_format='jpg',class_mode='binary')
train_it.next()


test_it = datagen.flow_from_directory(test_dir,batch_size=64,target_size = (20,20),save_to_dir=save_test_aug, save_prefix='aug', save_format='jpg',class_mode='binary')
test_it.next()
# for X_batch in datagen.flow_from_directory(train_dir, batch_size=9,,save_to_dir='inputs/Dataset_final/Train/aug_images',target_size = (20,20), save_prefix='aug', save_format='jpg',class_mode='binary'):
# 	# create a grid of 3x3 images
# 	for i in range(0, 9):
# 		pyplot.subplot(330 + 1 + i)
# 		pyplot.imshow(X_batch[i].reshape(28, 28), cmap=pyplot.get_cmap('gray'))
# 	# show the plot
# 	pyplot.show()
# 	break