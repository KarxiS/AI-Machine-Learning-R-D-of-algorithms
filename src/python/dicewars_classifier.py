# %% [markdown]
# Vítejte u prvního projektu do SUI.
# V rámci projektu Vás čeká několik cvičení, v nichž budete doplňovat poměrně malé fragmenty kódu (místo je vyznačeno pomocí `None` nebo `pass`).
# Pokud se v buňce s kódem již něco nachází, využijte/neničte to.
# Buňky nerušte ani nepřidávejte.
# Snažte se programovat hezky, ale jediná skutečně aktivně zakázaná, vyhledávaná a -- i opakovaně -- postihovaná technika je cyklení přes data (ať už explicitním cyklem nebo v rámci `list`/`dict` comprehension), tomu se vyhýbejte jako čert kříží a řešte to pomocí vhodancy operací lineární algebry.
# 
# Až budete s řešením hotovi, vyexportujte ho ("Download as") jako PDF i pythonovský skript a ty odevzdejte.
# Dbejte, aby bylo v PDF všechno vidět (nezůstal kód za okrajem stránky apod.).
# 
# U všech cvičení je uveden orientační počet řádků řešení.
# Berte ho prosím opravdu jako orientační, pozornost mu věnujte, pouze pokud ho významně překračujete.
#
# ---
# **English Translation:**
# Welcome to the first SUI project.
# In this project, you will complete several exercises where you will fill in small code fragments (marked with `None` or `pass`).
# If there is already something in the code cell, use it and do not destroy it.
# Do not delete or add cells.
# Try to program cleanly, but the only strictly forbidden technique is looping over data (explicitly or via list/dict comprehension). Avoid loops and use linear algebra operations instead.
#
# When finished, export it as a PDF and a Python script. Ensure everything is visible in the PDF.
# The suggested number of lines is indicative; only pay attention if you significantly exceed it.

# %%
import numpy as np
import copy
import matplotlib.pyplot as plt
import scipy.stats

# %% [markdown]
# # Přípravné práce
# Prvním úkolem v tomto projektu je načíst data, s nimiž budete pracovat.
# Vybudujte jednoduchou třídu, která se umí zkonstruovat z cesty k negativním a pozitivním příkladům, a bude poskytovat:
# - pozitivní a negativní příklady (`dataset.pos`, `dataset.neg` o rozměrech [N, 7])
# - všechny příklady a odpovídající třídy (`dataset.xs` o rozměru [N, 7], `dataset.targets` o rozměru [N])
# 
# K načítání dat doporučujeme využít `np.loadtxt()`.
# Netrapte se se zapouzdřováním a gettery, berte třídu jako Plain Old Data.
# 
# Načtěte trénovací (`{positives,negatives}.trn`), validační (`{positives,negatives}.val`) a testovací (`{positives,negatives}.tst`) dataset, pojmenujte je po řadě `train_dataset`, `val_dataset` a `test_dataset`. 
# 
# **(6 řádků)** 
#
# ---
# **English Translation:**
# # Preparatory work
# The first task is to load the data.
# Build a simple class that constructs from paths to positive and negative examples and provides:
# - positive and negative examples (`dataset.pos`, `dataset.neg` with dimensions [N, 7])
# - all examples and classes (`dataset.xs` [N, 7], `dataset.targets` [N])
#
# Use `np.loadtxt()` for loading. Don't worry about encapsulation; treat the class as Plain Old Data.
# Load training, validation, and test datasets as `train_dataset`, `val_dataset`, and `test_dataset`.

# %%
class BinaryDataset:
    # positive observation
    # 89 20 8.090909090909092 4.0 6 0.5 2
    def __init__(self, positiveFile, negativeFile):
        # open observation stored in a file
        pFile = open(positiveFile, "r")
        nFile = open(negativeFile, "r")

        # load observation into arrays
        self.pos = np.loadtxt(pFile)
        self.neg = np.loadtxt(nFile)
        positiveObservationCount = self.pos.shape[0]
        negativeObservationCount = self.neg.shape[0]

        # all observation array
        self.xs = np.concatenate((self.pos, self.neg))
        
        # label the rows
        self.targets = np.empty(positiveObservationCount + negativeObservationCount)
        self.targets[:positiveObservationCount] = 1
        self.targets[positiveObservationCount:] = 0


train_dataset = BinaryDataset('positives.trn', 'negatives.trn')
val_dataset = BinaryDataset('positives.val', 'negatives.val')
test_dataset = BinaryDataset('positives.tst', 'negatives.tst')

print('positives', train_dataset.pos.shape)
print('negatives', train_dataset.neg.shape)
print('xs', train_dataset.xs.shape)
print('targets', train_dataset.targets.shape)

# %% [markdown]
# V řadě následujících cvičení budete pracovat s jedním konkrétním příznakem. Naimplementujte proto funkci, která vykreslí histogram rozložení pozitivních a negativních příkladů z jedné sady. Nezapomeňte na legendu, ať je v grafu jasné, které jsou které. Funkci zavoláte dvakrát, vykreslete histogram příznaku `5` -- tzn. šestého ze sedmi -- pro trénovací a validační data
# 
# **(5 řádků)**
#
# ---
# **English Translation:**
# In the following exercises, you will work with a specific feature. Implement a function that plots a histogram of positive and negative examples. Include a legend. Call the function twice to plot feature `5` (the 6th feature) for training and validation data.

# %%
# feature of interest
FOI = 5

def plot_data(poss, negs):
    # plot dataset
    plt.hist(poss,color = 'red', label='Positive', bins=20, alpha=0.8)
    plt.hist(negs,color = 'blue', label='Negative', bins=20, alpha=0.8)
    plt.title('Data Distribution')
    plt.legend()
    plt.show()

plot_data(train_dataset.pos[:, FOI], train_dataset.neg[:, FOI])
plot_data(val_dataset.pos[:, FOI], val_dataset.neg[:, FOI])

# %% [markdown]
# ### Evaluace klasifikátorů
# Než přistoupíte k tvorbě jednotlivých klasifikátorů, vytvořte funkci pro jejich vyhodnocování.
# Nechť se jmenuje `evaluate` a přijímá po řadě klasifikátor, pole dat (o rozměrech [N, F]) a pole tříd ([N]).
# Jejím výstupem bude _přesnost_ (accuracy), tzn. podíl správně klasifikovaných příkladů.
# 
# Předpokládejte, že klasifikátor poskytuje metodu `.prob_class_1(data)`, která vrací pole posteriorních pravděpodobností třídy 1 pro daná data.
# Evaluační funkce bude muset provést tvrdé prahování (na hodnotě 0.5) těchto pravděpodobností a srovnání získaných rozhodnutí s referenčními třídami.
# Využijte fakt, že `numpy`ovská pole lze mj. porovnávat se skalárem.
# 
# **(3 řádky)**
#
# ---
# **English Translation:**
# ### Classifier Evaluation
# Before creating classifiers, create an evaluation function.
# Name it `evaluate`. It should accept a classifier, data [N, F], and targets [N].
# It outputs accuracy (the proportion of correctly classified examples).
# Assume the classifier has a `.prob_class_1(data)` method returning posterior probabilities. Threshold them at 0.5 for comparison.

# %%
def evaluate(classifier, inputs, targets):
    results = classifier.prob_class_1(inputs)
    results = results>=0.5
    correct = results==targets
    results = np.mean(correct)
    return results

class Dummy:
    def prob_class_1(self, xs):
        return np.asarray([0.2, 0.7, 0.7])

# should be 0.66
print(evaluate(Dummy(), None, np.asarray([0, 0, 1])))

# %% [markdown]
# ### Baseline
# Vytvořte klasifikátor, který ignoruje vstupní data.
# Jenom v konstruktoru dostane třídu, kterou má dávat jako tip pro libovolný vstup.
# Nezapomeňte, že jeho metoda `.prob_class_1(data)` musí vracet pole správné velikosti.
# 
# **(4 řádky)**
#
# ---
# **English Translation:**
# ### Baseline
# Create a classifier that ignores input data. It receives a class in its constructor to use as a prediction for any input. `.prob_class_1(data)` must return an array of the correct size.

# %%
class PriorClassifier():
    def __init__(self, inputClass):
        self.currentClass = inputClass

    def prob_class_1(self, data):
        return np.full_like(data, self.currentClass)

baseline = PriorClassifier(0)
val_acc = evaluate(baseline, val_dataset.xs[:, FOI], val_dataset.targets)
print('Baseline val acc:', val_acc)

# %% [markdown]
# # Generativní klasifikátory
# V této  části vytvoříte dva generativní klasifikátory, oba založené na Gaussovu rozložení pravděpodobnosti.
# 
# Začněte implementací funce, která pro daná 1-D data vrátí Maximum Likelihood odhad střední hodnoty a směrodatné odchylky Gaussova rozložení, které data modeluje.
# Funkci využijte pro natrénovaní dvou modelů: pozitivních a negativních příkladů.
# Získané parametry -- tzn. střední hodnoty a směrodatné odchylky -- vypíšete.
# 
# **(1 řádek)**
#
# ---
# **English Translation:**
# # Generative Classifiers
# Create two generative classifiers based on Gaussian distributions.
# Implement a function to return the Maximum Likelihood Estimate (MLE) of the mean and standard deviation for 1D data.
# Use it to train models for positive and negative examples.

# %%
def mle_gauss_1d(data):
    return np.mean(data), np.std(data)

mu_pos, std_pos = mle_gauss_1d(train_dataset.pos[:, FOI])
mu_neg, std_neg = mle_gauss_1d(train_dataset.neg[:, FOI])

print('Pos mean: {:.2f} std: {:.2f}'.format(mu_pos, std_pos))
print('Neg mean: {:.2f} std: {:.2f}'.format(mu_neg, std_neg))

# %% [markdown]
# Ze získaných parametrů vytvořte `scipy`ovská gaussovská rozložení `scipy.stats.norm`.
# S využitím jejich metody `.pdf()` vytvořte graf, v němž srovnáte skutečné a modelové rozložení pozitivních a negativních příkladů.
# Rozsah x-ové osy volte od -0.5 do 1.5 (využijte `np.linspace`) a u volání `plt.hist()` nezapomeňte nastavit `density=True`, aby byl histogram normalizovaný a dal se srovnávat s modelem.
# 
# **(2 + 8 řádků)**
#
# ---
# **English Translation:**
# Create `scipy.stats.norm` distributions using the obtained parameters. Use `.pdf()` to compare real and modeled distributions in a plot (x-range -0.5 to 1.5). Set `density=True` in `plt.hist()`.

# %%
# Gaussian distribution
def gaussDistr(meanValue, stdValue):
    result = scipy.stats.norm(loc=meanValue, scale=stdValue)
    return result

# range of X-axis
plt.xlim(-0.5, 1.5)

# positives real distrubution
plt.hist(train_dataset.pos[:, FOI], density=True,color = 'lightblue', label='Real [positives]', bins=20, alpha=0.8)

# positives model distrubution
xPos = np.linspace(-0.5, 1.5, 100)
gaussPos = gaussDistr(mu_pos, std_pos)
plt.plot(xPos, gaussPos.pdf(xPos), label='Model [positives]', color='blue')

# negatives real distribution
plt.hist(train_dataset.neg[:, FOI], density=True,color = 'pink', label='Real [negatives]', bins=20, alpha=0.8)

# negatives model distrubution
xNeg = np.linspace(-0.5, 1.5, 100)
gaussNeg = gaussDistr(mu_neg, std_neg)
plt.plot(xNeg, gaussNeg.pdf(xNeg), label='Model [negatives]', color='red')

plt.title('Real and Model Data distribution')
plt.legend()
plt.show()

# %% [markdown]
# Naimplementujte binární generativní klasifikátor. 
# Při konstrukci přijímá dvě rozložení poskytující metodu `.pdf()` a odpovídající apriorní pravděpodobnost tříd.
# Dbejte, aby Vám uživatel nemohl zadat neplatné apriorní pravděpodobnosti.
# Jako všechny klasifikátory v tomto projektu poskytuje metodu `prob_class_1()`.
# 
# **(9 řádků)**
#
# ---
# **English Translation:**
# Implement a binary generative classifier. It accepts two distributions (with `.pdf()`) and prior probabilities. Ensure priors are valid (sum to 1). Implement `prob_class_1()`.

# %%
class GenerativeClassifier2Class:
    def __init__(self, class0, class1, priorProbability0, priorProbability1):
        if (priorProbability1 < 0 or priorProbability1 > 1) or (priorProbability0 < 0 or priorProbability0 > 1) or (priorProbability1 + priorProbability0 != 1):
            raise ValueError('Prior probability needs to be in an interval of <0 ,1>')
        
        self.distr0 = class0
        self.distr1 = class1
        self.prob0 = priorProbability0
        self.prob1 = priorProbability1

    def prob_class_1(self, x):
        # P ( X | Class 0)
        likelihood0 = self.distr0.pdf(x)
        # P ( X | Class 1)
        likelihood1 = self.distr1.pdf(x)

        # P ( Class 0 )
        priorProbability0 = self.prob0
        # P ( Class 1 )
        priorProbability1 = self.prob1

        # P(X) = P ( X | Class 0) * P ( Class 0 ) + P ( X | Class 1) * P ( Class 1 )
        marginalProbability = (likelihood0 * priorProbability0) + (likelihood1 * priorProbability1)

        # P ( Class 1 | X ) aka prob_class_1
        posteriorProbability = (likelihood1 * priorProbability1) / marginalProbability

        return posteriorProbability


# %% [markdown]
# Nainstancujte dva generativní klasifikátory: jeden s rovnoměrnými priory a jeden s apriorní pravděpodobností 0.75 pro třídu 0 (negativní příklady).
# Pomocí funkce `evaluate()` vyhodnotíte jejich úspěšnost na validačních datech.
# 
# **(2 řádky)**
#
# ---
# **English Translation:**
# Instantiate two generative classifiers: one with uniform priors and one with 0.75 prior for class 0. Evaluate them on validation data.

# %%
# uniform priors 0.5, 0.5
# priors 0.75, 0.25
classifier_flat_prior = GenerativeClassifier2Class(class0 = gaussNeg, class1 = gaussPos, priorProbability0 = 0.50, priorProbability1 = 0.50)
classifier_full_prior = GenerativeClassifier2Class(class0 = gaussNeg, class1 = gaussPos, priorProbability0 = 0.75, priorProbability1 = 0.25)

print('flat:', evaluate(classifier_flat_prior, val_dataset.xs[:, FOI], val_dataset.targets))
print('full:', evaluate(classifier_full_prior, val_dataset.xs[:, FOI], val_dataset.targets))

# %% [markdown]
# Vykreslete průběh posteriorní pravděpodobnosti třídy 1 jako funkci příznaku 5, opět v rozsahu <-0.5; 1.5> pro oba klasifikátory.
# Do grafu zakreslete i histogramy rozložení trénovacích dat, opět s `density=True` pro zachování dynamického rozsahu.
# 
# **(8 řádků)**
#
# ---
# **English Translation:**
# Plot the posterior probability of class 1 as a function of feature 5 (-0.5 to 1.5) for both classifiers. Include training data histograms with `density=True`.

# %%
# range of X-axis
plt.xlim(-0.5, 1.5)
plt.ylim(0, 1.5)

# define range for posterior probability graph
xPost = np.linspace(-0.5, 1.5, 100)

# posterior probability for class 1
posterior_flat = [classifier_flat_prior.prob_class_1(x) for x in xPost]
posterior_full = [classifier_full_prior.prob_class_1(x) for x in xPost]

# draw posterior probability
plt.hist(train_dataset.pos[:, FOI], density=True, color = 'lightblue', label='Train Dataset [positives]', bins=20, alpha=0.8)
plt.plot(xPost, posterior_flat, label='Flat Priors (0.5, 0.5)', color='blue')

plt.hist(train_dataset.neg[:, FOI], density=True, color = 'pink', label='Train Dataset [negative]', bins=20, alpha=0.8)
plt.plot(xPost, posterior_full, label='Full Priors (0.75, 0.25)', color='red')

plt.title('Posterior Probability of class 1 FOI [5]')
plt.legend()
plt.show()

# %% [markdown]
# # Diskriminativní klasifikátory
# V následující části budete pomocí (lineární) logistické regrese přímo modelovat posteriorní pravděpodobnost třídy 1.
# Modely budou založeny čistě na NumPy, takže nemusíte instalovat nic dalšího.
# Nabitějších toolkitů se dočkáte ve třetím projektu.
#
# ---
# **English Translation:**
# # Discriminative Classifiers
# Use (linear) logistic regression to model the posterior probability of class 1. These models are based purely on NumPy.

# %%
def logistic_sigmoid(x):
    return np.exp(-np.logaddexp(0, -x))

def binary_cross_entropy(probs, targets):
    return np.sum(-targets * np.log(probs) - (1-targets)*np.log(1-probs)) 

class LogisticRegressionNumpy:
    def __init__(self, dim):
        self.w = np.array([0.0] * dim)
        self.b = np.array([0.0])
        
    def prob_class_1(self, x):
        return logistic_sigmoid(x @ self.w + self.b)

# %% [markdown]
# Diskriminativní klasifikátor očekává, že dostane vstup ve tvaru `[N, F]`.
# Pro práci na jediném příznaku bude tedy zapotřebí vyřezávat příslušná data v správném formátu (`[N, 1]`). 
# Doimplementujte třídu `FeatureCutter` tak, aby to zařizovalo volání její instance.
# Který příznak se použije, nechť je konfigurováno při konstrukci.
# 
# Může se Vám hodit `np.newaxis`.
# 
# **(2 řádky)**
#
# ---
# **English Translation:**
# Discriminative classifiers expect input as `[N, F]`. For a single feature, reshape it to `[N, 1]`. Implement `FeatureCutter` to handle this.

# %%
class FeatureCutter:
    def __init__(self, fea_id):
        self.FOI = fea_id
        
    def __call__(self, x):
        return x[:, self.FOI][:, np.newaxis]

# %% [markdown]
# Dalším krokem je implementovat funkci, která model vytvoří a natrénuje.
# Jejím výstupem bude (1) natrénovaný model, (2) průběh trénovací loss a (3) průběh validační přesnosti.
# Neuvažujte žádné minibatche, aktualizujte váhy vždy na celém trénovacím datasetu.
# Po každém kroku vyhodnoťte model na validačních datech.
# Jako model vracejte ten, který dosáhne nejlepší validační přesnosti.
# Jako loss použijte binární cross-entropii  a logujte průměr na vzorek.
# Pro výpočet validační přesnosti využijte funkci `evaluate()`.
# Oba průběhy vracejte jako obyčejné seznamy.
# 
# **(cca 11 řádků)**
#
# ---
# **English Translation:**
# Implement a function to create and train the model. Output: (1) trained model, (2) training loss history, (3) validation accuracy history. Update weights on the full dataset (no minibatches). Return the model with the best validation accuracy. Use Binary Cross-Entropy loss.

# %%
def train_logistic_regression(nb_epochs, lr, in_dim, fea_preprocessor):
    model = LogisticRegressionNumpy(in_dim)
    best_model = copy.deepcopy(model)
    losses = []
    accuracies = []
    
    train_X = fea_preprocessor(train_dataset.xs)
    train_t = train_dataset.targets
    
    # constant to prevent log(0) warning in binary_cross_entropy (loss)
    epsilon = 1e-15

    val_X = fea_preprocessor(val_dataset.xs)
    val_t = val_dataset.targets
    bestAccuracy = 0
    for currentEpoch in range(nb_epochs):
        # currentPrediction is <0 , 1>
        currentPrediction = model.prob_class_1(train_X)
        
        # currentPrediction is (0 , 1) <eps , 1 - eps>
        currentPrediction = np.clip(currentPrediction, epsilon, 1 - epsilon)
        
        # loss this epoch
        currentLoss = binary_cross_entropy(currentPrediction, train_t) / len(train_t)
        losses.append(currentLoss)
        
        # error this epoch
        currentError = currentPrediction - train_t
        
        # get weight & bias arguments for the new model
        currentGradientWeight = np.dot(train_X.T, currentError) / len(train_t)
        currentGradientBias = np.sum(currentError) / len(train_t)
        
        # update weight & bias for the new model
        model.w -= lr * currentGradientWeight
        model.b -= lr * currentGradientBias
        
        # accuracy this epoch
        validationAccuracy = evaluate(model, val_X, val_t)
        accuracies.append(validationAccuracy)

        # if the new model is better, replace the best old model
        if validationAccuracy > bestAccuracy:
            bestAccuracy = validationAccuracy
            best_model = copy.deepcopy(model)
        
    return best_model, losses, accuracies

# %% [markdown]
# Funkci zavolejte a natrénujte model.
# Uveďte zde parametry, které vám dají slušný výsledek.
# Měli byste dostat přesnost srovnatelnou s generativním klasifikátorem s nastavenými priory.
# Neměli byste potřebovat víc, než 100 epoch.
# Vykreslete průběh trénovací loss a validační přesnosti, osu x značte v epochách.
# 
# V druhém grafu vykreslete histogramy trénovacích dat a pravděpodobnost třídy 1 pro x od -0.5 do 1.5, podobně jako výše u generativních klasifikátorů.
# 
# **(1 + 5 + 8 řádků)**
#
# ---
# **English Translation:**
# Train the model with suitable parameters (should achieve accuracy comparable to the generative classifier in <100 epochs). Plot loss and accuracy history. In a second plot, show histograms and class 1 probability (-0.5 to 1.5).

# %%
disc_fea5, losses, accuracies = train_logistic_regression(100, 2, 1, FeatureCutter(FOI))


# graph 1 - accuracy & losses of the final model's training over epochs
xPost = np.linspace(0, 100, 100)
plt.xlim(0, 100)
plt.plot(xPost, accuracies, label='Accuracies', color='blue')
plt.plot(xPost, losses, label='Losses', color='red')
plt.title('Accuracies & Losses Over Epochs')
plt.legend()
plt.show()

print('w', disc_fea5.w.item(), 'b', disc_fea5.b.item())

# graph 2 - result of the final model's training 
plt.xlim(-0.5, 1.5)
plt.ylim(0, 1.5)
xPost = np.linspace(-0.5, 1.5, 100)[:, np.newaxis]
plt.hist(train_dataset.pos[:, FOI], density=True,color = 'lightblue', label='Train Dataset [positive]', bins=20, alpha=0.8)
plt.hist(train_dataset.neg[:, FOI], density=True,color = 'pink', label='Train Dataset [negative]', bins=20, alpha=0.8)
regressionResult = [disc_fea5.prob_class_1(x) for x in xPost]
plt.plot(xPost, regressionResult, label='Probability of class 1', color='blue')
plt.title('Posterior Probability of Class 1 FOI [5]')
plt.legend()
plt.show()

print('disc_fea5:', evaluate(disc_fea5, val_dataset.xs[:, FOI][:, np.newaxis], val_dataset.targets))

# %% [markdown]
# ## Všechny vstupní příznaky
# V posledním cvičení natrénujete logistickou regresi, která využije všechn sedm vstupních příznaků.
# Zavolejte funkci z předchozího cvičení, opět vykreslete průběh trénovací loss a validační přesnosti.
# Měli byste se dostat nad 90 % přesnosti.
# 
# Může se Vám hodit `lambda` funkce.
# 
# **(1 + 5 řádků)**
#
# ---
# **English Translation:**
# ## All Input Features
# Train logistic regression using all 7 features. Plot loss and accuracy. Accuracy should exceed 90%.

# %%
disc_full_fea, losses, accuracies = train_logistic_regression(800, 0.001, 7, lambda x: x)

# training the model over 800 epochs using 0.001 learning rate results in over 90% accuracy
xPost = np.linspace(0, 800, 800)
plt.xlim(0, 800)
plt.plot(xPost, accuracies, label='Accuracies', color='blue')
plt.plot(xPost, losses, label='Losses', color='red')
plt.title('Accuracies & Losses Over Epochs')
plt.legend()
plt.show()

# %% [markdown]
# # Závěrem
# Konečně vyhodnoťte všech pět vytvořených klasifikátorů na testovacích datech.
# Stačí doplnit jejich názvy a předat jim odpovídající příznaky.
# Nezapomeňte, že u logistické regrese musíte zopakovat formátovací krok z `FeatureCutter`u.
#
# ---
# **English Translation:**
# # Conclusion
# Finally, evaluate all five classifiers on the test data. Use appropriate features for each.

# %%
xs_full = test_dataset.xs
xs_foi = test_dataset.xs[:, FOI]
targets = test_dataset.targets

print('Baseline:', evaluate(baseline, xs_foi, targets))
print('Generative classifier (w/o prior):', evaluate(classifier_flat_prior, xs_foi, targets))
print('Generative classifier (correct):', evaluate(classifier_full_prior, xs_foi, targets))
print('Logistic regression:', evaluate(disc_fea5, xs_foi[:, np.newaxis], targets))
print('logistic regression all features:', evaluate(disc_full_fea,xs_full , targets))

# %% [markdown]
# Blahopřejeme ke zvládnutí projektu! Nezapomeňte (1) spustit celý notebook načisto (Kernel -> Restart & Run all), (2) zkontrolovat, že všechny výpočty prošly podle očekávání, a (3) před odevzdáním.
# 
# Mimochodem, vstupní data nejsou synteticky generovaná.
# Nasbírali jsme je z baseline řešení historicky prvního SUI projektu; vaše klasifikátory v tomto projektu predikují, že daný hráč vyhraje dicewars, takže by se daly použít jako heuristika pro ohodnocování listových uzlů ve stavovém prostoru hry.
# Pro představu, data jsou z pozic pět kol před koncem partie pro daného hráče.
# Poskytnuté příznaky popisují globální charakteristiky stavu hry jako je například poměr délky hranic předmětného hráče k ostatním hranicím.
# Nejeden projekt v ročníku 2020 realizoval požadované "strojové učení" v agentovi hrajicím dicewars kopií domácí úlohy, která byla předchůdkyní tohoto projektu.
#
# ---
# **English Translation:**
# Congratulations on finishing the project! (1) Restart & Run All, (2) check results, (3) submit.
# Note: The data is not synthetic; it's from a baseline solution of a previous project. Your classifiers predict if a player wins Dicewars, potentially acting as a heuristic for evaluating game states.

# %%
