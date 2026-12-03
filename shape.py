import cv2
img = cv2.imread(
    r'C:\Users\sreed\VSCODE_CoDING\Project_Phase_1\Captured_images\29-Dec-2022-15_32_39.jpg')
img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
img = img.reshape(48, 48, 1)

print(img.shape)
