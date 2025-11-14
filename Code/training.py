# train.py
print(">>> Start training script")

from utilities import load_mnist_images, load_mnist_labels
from model import NeuralNetwork
import numpy as np
import matplotlib.pyplot as plt

if __name__ == "__main__":
    X_train = load_mnist_images('../Dataset/train-images.idx3-ubyte')
    y_train = load_mnist_labels('../Dataset/train-labels.idx1-ubyte')
    X_test = load_mnist_images('../Dataset/t10k-images.idx3-ubyte')
    y_test = load_mnist_labels('../Dataset/t10k-labels.idx1-ubyte')

    nn = NeuralNetwork(input_size=784, hidden_size=128, output_size=10, lr=0.1)

    epochs = 10
    batch_size = 100

    for epoch in range(epochs):
        permutation = np.random.permutation(X_train.shape[0])
        X_train, y_train = X_train[permutation], y_train[permutation]

        for i in range(0, X_train.shape[0], batch_size):
            X_batch = X_train[i:i+batch_size]
            y_batch = y_train[i:i+batch_size]
            y_pred = nn.forward(X_batch)
            nn.backward(X_batch, y_batch)

        train_pred = np.argmax(nn.forward(X_train[:1000]), axis=1)
        acc = np.mean(train_pred == y_train[:1000])
        print(f"Epoch {epoch+1}/{epochs} - Accuracy: {acc:.4f}")

    # Rysowanie interaktywne
    print("\nNarysuj cyfrę na ekranie")
    
    from scipy.ndimage import center_of_mass, shift
    from matplotlib.widgets import Button
    
    drawing = np.zeros((28, 28))
    fig = plt.figure(figsize=(8, 6))
    ax = plt.subplot(111)
    plt.subplots_adjust(bottom=0.2)
    ax.set_title("Narysuj cyfrę (lewy przycisk myszy)")
    img_plot = ax.imshow(drawing, cmap='gray', vmin=0, vmax=1)
    ax.axis('off')
    
    # Tekst z predykcją
    prediction_text = ax.text(14, -2, "", ha='center', fontsize=16, color='blue', weight='bold')
    
    def on_draw(event):
        if event.inaxes == ax and event.button == 1:
            x, y = int(event.xdata), int(event.ydata)
            for dx in range(-1, 2):
                for dy in range(-1, 2):
                    nx, ny = x + dx, y + dy
                    if 0 <= nx < 28 and 0 <= ny < 28:
                        dist = np.sqrt(dx**2 + dy**2)
                        intensity = max(0, 1 - dist / 1.5)
                        drawing[ny, nx] = min(1, drawing[ny, nx] + intensity * 0.6)
            img_plot.set_data(drawing)
            fig.canvas.draw()
    
    def predict(event):
        if np.sum(drawing) > 0:
            # Centrowanie
            cy, cx = center_of_mass(drawing)
            shift_y, shift_x = 14 - cy, 14 - cx
            drawing_centered = shift(drawing, (shift_y, shift_x), mode='constant')
            
            # Predykcja
            pred = np.argmax(nn.forward(drawing_centered.reshape(1, 784)), axis=1)[0]
            prediction_text.set_text(f"Predykcja: {pred}")
            fig.canvas.draw()
            print(f"Predykcja: {pred}")
    
    def clear(event):
        drawing[:] = 0
        img_plot.set_data(drawing)
        prediction_text.set_text("")
        fig.canvas.draw()
    
    # Przyciski
    ax_predict = plt.axes([0.3, 0.05, 0.2, 0.075])
    ax_clear = plt.axes([0.55, 0.05, 0.2, 0.075])
    btn_predict = Button(ax_predict, 'Przewiduj')
    btn_clear = Button(ax_clear, 'Wyczyść')
    
    btn_predict.on_clicked(predict)
    btn_clear.on_clicked(clear)
    
    fig.canvas.mpl_connect('button_press_event', on_draw)
    fig.canvas.mpl_connect('motion_notify_event', on_draw)
    plt.show()