import tkinter as tk
from PIL import Image, ImageDraw, ImageOps
import numpy as np

class MNISTDrawingCanvas:
    def __init__(self, model):
        self.model = model
        self.root = tk.Tk()
        self.root.title("MNIST Real-Time Predictor")
        self.root.resizable(False, False)
        
        self.canvas_size = 280 
        
        self.canvas = tk.Canvas(self.root, width=self.canvas_size, height=self.canvas_size, bg="black")
        self.canvas.pack(side=tk.LEFT, padx=10, pady=10)
        
        self.info_frame = tk.Frame(self.root)
        self.info_frame.pack(side=tk.RIGHT, padx=20, fill=tk.Y)
        
        self.prediction_label = tk.Label(self.info_frame, text="Draw a number...", font=("Helvetica", 24, "bold"))
        self.prediction_label.pack(pady=20)
        
        self.clear_button = tk.Button(self.info_frame, text="Clear Canvas", font=("Helvetica", 12), command=self.clear_canvas)
        self.clear_button.pack(pady=10)
        
        self.image = Image.new("L", (self.canvas_size, self.canvas_size), "black")
        self.draw = ImageDraw.Draw(self.image)
        
        self.canvas.bind("<B1-Motion>", self.paint)
        self.canvas.bind("<ButtonRelease-1>", self.predict)
        
        self.root.mainloop()

    def paint(self, event):
        r = 8
        x1, y1 = (event.x - r), (event.y - r)
        x2, y2 = (event.x + r), (event.y + r)
        
        self.canvas.create_oval(x1, y1, x2, y2, fill="white", outline="white")
        self.draw.ellipse([x1, y1, x2, y2], fill="white")
        
        self.predict()

    def clear_canvas(self):
        self.canvas.delete("all")
        self.image = Image.new("L", (self.canvas_size, self.canvas_size), "black")
        self.draw = ImageDraw.Draw(self.image)
        self.prediction_label.config(text="Draw a number...")

    def predict(self, event=None):
        img_resized = self.image.resize((28, 28), Image.Resampling.LANCZOS)
        
        img_array = np.array(img_resized)
        
        img_flattened = img_array.flatten() / 255.0
        
        output = self.model.feedforward(img_flattened.tolist())
        
        prediction = np.argmax(output)
        confidence = output[prediction]
        
        self.prediction_label.config(text=f"Prediction: {prediction}\n({confidence*100:.1f}%)")

