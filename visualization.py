import matplotlib.pyplot as plt

acc_sin = 1.0 #precision sin errores 
acc_con =  0.8888888889 #precision con errores 

#graffic

plt.bar(["Without Errors", "With Errors"], [acc_sin , acc_con], color = ["green", "red"])
plt.ylim(0, 1.1)
plt.ylabel("Model Accuracy")
plt.title("Impact of Label Errors on Model Performance")

for i, v in enumerate([acc_sin, acc_con]):
    plt.text(i, v + 0.2, f"{v:.2f}", ha="center", fontweight = "bold")

plt.savefig("graph.png")

plt.show()