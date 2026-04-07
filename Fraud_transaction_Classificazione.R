creditcard <- read.csv("creditcard.csv")

str(creditcard)


#Analisi della Variabile Dipendente (Y)
#Questo serve a mostrare la distribuzione della classe che vogliamo prevedere.
## ANALISI DELLA VARIABILE DIPENDENTE (Class)
install.packages('ggplot2')
library(ggplot2)
ggplot(creditcard, aes(x = Class, fill = Class)) +
  geom_bar() + 
  labs(title = "Distribuzione della Variabile Dipendente",
       subtitle = "Frequenza delle classi: Transazioni Normale vs Transazioni Fraud",
       x = "Variabile Dipendente (Y)", y = "Conteggio") +
  theme_minimal()

#Analisi dei Predittori (X) rispetto alla Dipendente (Y)
#Invece dei boxplot, usiamo i Density Plot che mostrano molto meglio 
#la capacità di separazione di ogni predittore.

## PREDITTORE 1: Amount
ggplot(creditcard, aes(x = Amount, fill = Class)) +
  geom_density(alpha = 0.5) + 
  labs(title = "Capacità discriminante del Predittore: Amount",
       x = "Predittore X1 (Valore numerico)", y = "Densità") +
  theme_light()
###

#Analisi
###### CONFRONTO TRA MODELLI 

install.packages("aplore3")
library(aplore3)


summary(creditcard)
str(creditcard)

creditcard$Class <- factor(creditcard$Class,
                           levels = c(0, 1),
                           labels = c("Normale", "Fraud"))

#elinimo variabili
creditcard$Time <- NULL

#check per trovare NA                   
colSums(is.na(creditcard))

# Campione di apprendimento e campione test
set.seed(123)
n <- nrow(creditcard) 
nl <- floor(n*.75)
nt <- n - nl

ind <- sample(1:n, size = nl, replace = F)

c.app <- creditcard[ind, ] #campione apprendimento. #se voglio togliere colonne meglio farlo
c.test <- creditcard[-ind, ] #campione test        #come fatto nello script CLASSIFICAZIONE_LDA_NB (prove)

# REGRESSIONE LOGISTICA
#MODELLO CON SOLO INTERCETTA
log1 <- glm(Class~1, data = c.app, family = "binomial") 
summary(log1)

#MODELLO FULL
logC <- glm(Class~., data = c.app, family = "binomial") 
summary(logC)

library(MASS)
? stepAIC
logStep <- stepAIC(log1, scope = formula(logC), direction = "both",
                   trace = TRUE)
summary(logStep)

formula(logStep)

#MIGLIOR MODELLO SCELTO DA STEPAIC
ff<- as.formula(Class ~ V14 + V10 + V4 + V16 + V8 + V5 + V21 + V22 + V13 + V23 + 
                  V27 + V20 + V9 + V28 + V12 + V1)

logStep2 <- stepAIC(logStep, scope = ff, direction = "both",
                    trace = TRUE)
summary(logStep2)


round(exp(logStep2$coefficients),3)

#previsioni - Validation set 
#calcola la probabilità (un numero tra 0 e 1) che un paziente appartenga alla classe "Died"
#In questo momento y.pred è un vettore di numeri (0 e 1).
y.pred<-round(predict(logStep2, newdata=c.test, type="response"))

#Trasforma quei numeri (0 e 1) in categorie leggibili.
#Serve a rendere i risultati confrontabili con la colonna originale c.test$sta (che è un factor)
#e a rendere la tabella di contingenza (table) comprensibile a colpo d'occhio.
y.pred<-factor(y.pred, labels = c("Normale","Fraud"))

table(c.test$Class)

table(y.pred,c.test$Class)

# Calcolo del tasso di errore (Misclassification Rate)
error_rate <- 1 - sum(diag(table(y.pred, c.test$Class))) / nrow(c.test)

# Stampa del risultato
cat("--- Valutazione Modello  ---\n")
cat(paste0("Tasso di errore (Misclassification Rate): ", round(error_rate * 100, 2), "%\n"))
cat(paste0("Accuratezza del modello: ", round((1 - error_rate) * 100, 2), "%\n"))
cat("-------------------------------\n")

#Kfold 
install.packages('caret')
library(caret)
# Impostiamo una 10-Fold Cross-Validation
train_control <- trainControl(method = "cv", number = 10)
# Eseguiamo la Cross-Validation per il modello Logistico
# Usiamo 'glm' con family='binomial' per la logistica

cv_model <- train(Class ~ V14 + V10 + V4 + V16 + V8 + V5 + V21 + 
                    V22 + V13 + V23 + V27 + V20 + V9 + V28 + V12 + V1, 
                  data = c.app, 
                  method = "glm", 
                  family = "binomial",
                  trControl = train_control)

# Visualizza i risultati medi della CV
print(cv_model)
# Per vedere l'accuratezza finale media
final_acc_cv <- cv_model$results$Accuracy
cat("Accuratezza media stimata con CV:", round(final_acc_cv, 4), "\n")

#### LDA
linear <- lda(Class ~ ., c.app)
linear

attributes(linear)

pred.lda <- predict(linear, c.app)
round(pred.lda$posterior,3) #se la probabilità supera il 0.5, il paziente è considerato deceduto (previsione)
ldahist(data = pred.lda$x[,1], g = c.app$Class) #non spiega bene perchè si sovrappongono gli istogrammi
#l'analisi discriminante generalmente su variabili qualitative non funziona bene.



# Confusion matrix
p1 <- predict(linear, c.test)$class #dammi la classe stimata
tab <- table(Predicted = p1,
             Actual = c.test$Class) #questa è la classe reale
tab #ora i falsi negativi sono 6/11

1-sum(diag(tab))/sum(tab) 

# Calcolo del tasso di errore per LDA
lda_error_rate <- 1 - sum(diag(tab)) / sum(tab)

# Stampa del risultato e confronto
cat("--- Valutazione Modello LDA  ---\n")
cat(paste0("Tasso di errore LDA: ", round(lda_error_rate * 100, 2), "%\n"))
cat("--------------------------------------\n")


#kfold 10
install.packages('caret')
install.packages('MASS')
library(caret)
library(MASS)

# 1. Definiamo il controllo della Cross-Validation (es. 10-fold)
# Usiamo lo stesso 'train_control' se vogliamo confrontare i modelli alla pari
control_lda <- trainControl(method = "cv", number = 10)

# 2. Eseguiamo la Cross-Validation per LDA
cv_lda_model <- train(Class ~ ., 
                      data = c.app, # Usiamo il training set originale
                      method = "lda", 
                      trControl = control_lda)

# 3. Visualizziamo i risultati medi
print(cv_lda_model)

# 4. Estraiamo l'accuratezza media
acc_lda_cv <- cv_lda_model$results$Accuracy
cat("\n--- Risultato Cross-Validation LDA ---\n")
cat(paste0("Accuratezza media (10-fold): ", round(acc_lda_cv * 100, 2), "%\n"))
cat(paste0("Tasso di errore stimato (CV): ", round((1 - acc_lda_cv) * 100, 2), "%\n"))

# QDA 

### FUNZIONA
#QDA RICHIEDE CHE I PREDITTORI SIANO NUMERICI PER CALCOLARE LE MATRICI DI COVARIANZA, 
#POSSO RISOLVERE TRASFORMANDO I MIEI PREDITTORI IN DUMMYQDA RICHIEDE CHE I PREDITTORI 
#SIANO NUMERICI PER CALCOLARE LE MATRICI DI COVARIANZA, POSSO RISOLVERE TRASFORMANDO I MIEI PREDITTORI IN DUMMY
#COME HO FATTO NEL CICLO FOR A RIGA 331
? qda
qda.model <- qda(c.app[,-30],#toglie la variabile risposta
                 grouping = c.app$Class) #mette solo la variabile rispsota

qda.model
names(qda.model)

c.test2<-c.test[,-30]#dobbiamo fare la previsione sul campione test e deve avere solo le x
qda.preds <- predict(qda.model, c.test2) #faccio la previsione. messaggio di errore perchè in ctest2 ci sono variabili quanlitative. dobbiamo trasformarle in variabili quantitative

#le trasformo
for(j in 2:ncol(c.test)){
  if (is.factor(c.test[,j]) || is.character(c.test[,j]))
    c.test2[,j-1]<- as.numeric(c.test[,j])
} #j-1 perchè togli la prima colonna
str(c.test2)

qda.preds <- predict(qda.model, c.test2)$class #contiene le classi stimate dal campione test dalla qda

acc <- length(which(qda.preds == c.test$Class))/length(c.test$Class) 
print(paste0("Missclassification Error of QDA is: " , round(1-acc, 2)))
table(qda.preds,c.test$Class) 

#kfold 10
library(caret)
library(MASS)

# 1. Preparazione dati: usiamo la versione numerica del dataset
# Caret lavora meglio se la Y e le X sono nello stesso dataframe numerico
# Creiamo un dataset numerico per la CV basandoci sulla tua logica
c.app_num <- c.app
for(j in 1:ncol(c.app_num)){
  if (is.factor(c.app_num[,j]) && names(c.app_num)[j] != "Class")
    c.app_num[,j] <- as.numeric(c.app_num[,j])
}

# 2. Impostiamo il controllo della Cross-Validation
control_qda <- trainControl(method = "cv", number = 10)

# 3. Eseguiamo la Cross-Validation per QDA
# Il metodo "qda" di caret caricherà automaticamente la libreria MASS
cv_qda_model <- train(Class ~ ., 
                      data = c.app_num, 
                      method = "qda", 
                      trControl = control_qda)

# 4. Visualizziamo i risultati medi
print(cv_qda_model)

# 5. Estraiamo l'accuratezza e l'errore medio
acc_qda_cv <- cv_qda_model$results$Accuracy
cat("\n--- Risultato Cross-Validation QDA ---\n")
cat(paste0("Accuratezza media (10-fold): ", round(acc_qda_cv * 100, 2), "%\n"))
cat(paste0("Tasso di errore stimato (CV): ", round((1 - acc_qda_cv) * 100, 2), "%\n"))

##### NB
library(e1071)
classifier=naiveBayes(x = c.app[,-30], #togli variabile risposta 
                      y = c.app[,30]) #solo variabile risposta 

classifier #in output mi da le probabilità a priori e quelle condizionate

# PREDIZIONI USANDO IL TEST SET
Y_Pred=predict(classifier,newdata = c.test) #facciamo la previsione

Y_Pred

# Calcolo accuratezza e tasso di errore
acc <- length(which(Y_Pred == c.test$Class)) / length(c.test$Class)
error_nb <- 1 - acc

# Stampa dei risultati
cat("--- Risultati Naive Bayes  ---\n")
cat(paste0("Accuratezza del modello: ", round(acc * 100, 2), "%\n"))
cat(paste0("Missclassification Error of NB is: ", round(error_nb, 2), "\n"))



##confronto i modelli utili per calcolo curva ROC
#ESTRAZIONE PROBABILITÀ (VERSIONE CORRETTA)
y.pred.log <- round(predict(logStep2, newdata=c.test, type="response"), 4)
y.pred.lda <- predict(linear, c.test)$posterior[, 2]
y.pred.qda <- predict(qda.model, c.test2)$posterior[, 2]
y.pred.nb  <- predict(classifier, newdata = c.test, type="raw")[, 2]



# Installazione del pacchetto pROC (se non già installato)
if (!requireNamespace("pROC", quietly = TRUE)) {
  install.packages("pROC")
}

# Caricamento del pacchetto pROC
library(pROC)

actual <- as.numeric(c.test$Class)-1

# Calcolo della curva ROC
roc_curve.log <- roc(actual, y.pred.log)
roc_curve.lda <- roc(actual, y.pred.lda)
roc_curve.qda <- roc(actual, y.pred.qda)
roc_curve.nb <- roc(actual, y.pred.nb)


# Disegno della curva ROC
plot(roc_curve.log, col = "blue", main = "ROC Curve")
#abline(a = 0, b = 1, lty = 2, col = "red")  # Linea di riferimento (random classifier)
lines(roc_curve.lda, col = "green", lwd = 2)
lines(roc_curve.qda, col = "purple", lwd = 2)
lines(roc_curve.nb, col = "orange", lwd = 2)

legend("bottomright", c("log", "lda", "qda", "nb"),
       pch="____", col = c("blue", "green", "purple", "orange"))

# Calcolo dell'AUC (Area Under the Curve)
auc_value <- auc(roc_curve.log)
cat("Area Under the Curve (AUC) LOG:", auc_value, "\n")

auc_value <- auc(roc_curve.lda)
cat("Area Under the Curve (AUC) LDA:", auc_value, "\n")

auc_value <- auc(roc_curve.qda)
cat("Area Under the Curve (AUC) QDA:", auc_value, "\n")

auc_value <- auc(roc_curve.nb)
cat("Area Under the Curve (AUC) NB:", auc_value, "\n")




