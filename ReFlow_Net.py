import tensorflow as tf
import tensorflow as tf
from tensorflow.keras.layers import (
    Input, ConvLSTM1D, Conv1D, LSTM, Dense, Flatten,
    Concatenate, Dropout, LayerNormalization,
    BatchNormalization, GlobalAveragePooling1D,
    Bidirectional, SpatialDropout1D, Reshape,
    Add, Multiply, GRU, Attention, LeakyReLU,
    MaxPooling1D, AveragePooling1D, TimeDistributed
)
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.regularizers import l1_l2
from tensorflow.keras.activations import swish
from tensorflow.keras.initializers import HeNormal
def build_model(convlstm_shape, conv_shape, lstm_shape):
    l1_factor = 1e-5
    l2_factor = 1e-4
    dropout_rate = 0.4
    initializer = HeNormal()
    def activation_fn(x):
        return swish(x)
    convlstm_input = Input(shape=convlstm_shape, name='convlstm_input')
    x = ConvLSTM1D(filters=48, kernel_size=1, padding='same',
                 return_sequences=True,
                 kernel_regularizer=l1_l2(l1=l1_factor, l2=l2_factor),
                 kernel_initializer=initializer,
                 recurrent_initializer=initializer,
                 bias_initializer=initializer)(convlstm_input)
    x = LayerNormalization(gamma_initializer=initializer, beta_initializer='zeros')(x)
    x = activation_fn(x)
    x = ConvLSTM1D(filters=96, kernel_size=1, padding='same',
                 return_sequences=False,
                 kernel_regularizer=l1_l2(l1=l1_factor, l2=l2_factor),
                 kernel_initializer=initializer,
                 recurrent_initializer=initializer,
                 bias_initializer=initializer)(x)
    x = LayerNormalization(gamma_initializer=initializer, beta_initializer='zeros')(x)
    x = activation_fn(x)
    x = Flatten()(x)
    x = Dropout(dropout_rate)(x)
    convlstm = Dense(96, kernel_regularizer=l1_l2(l1=l1_factor, l2=l2_factor),
                  kernel_initializer=initializer,
                  bias_initializer=initializer)(x)
    convlstm = LayerNormalization(gamma_initializer=initializer, beta_initializer='zeros')(convlstm)
    convlstm = activation_fn(convlstm)
    conv_input = Input(shape=conv_shape, name='conv_input')
    y = Conv1D(filters=48, kernel_size=1, padding='same',
              kernel_regularizer=l1_l2(l1=l1_factor, l2=l2_factor),
              kernel_initializer=initializer,
              bias_initializer=initializer)(conv_input)
    y = LayerNormalization(gamma_initializer=initializer, beta_initializer='zeros')(y)
    y = activation_fn(y)
    y = Flatten()(y)
    y = Dropout(dropout_rate)(y)
    conv = Dense(96, kernel_regularizer=l1_l2(l1=l1_factor, l2=l2_factor),
               kernel_initializer=initializer,
               bias_initializer=initializer)(y)
    conv = LayerNormalization(gamma_initializer=initializer, beta_initializer='zeros')(conv)
    conv = activation_fn(conv)
    lstm_input = Input(shape=lstm_shape, name='lstm_input')
    z = Bidirectional(GRU(32, return_sequences=True,
                        kernel_regularizer=l1_l2(l1=l1_factor, l2=l2_factor),
                        kernel_initializer=initializer,
                        recurrent_initializer=initializer,
                        bias_initializer=initializer))(lstm_input)
    z = LayerNormalization(gamma_initializer=initializer, beta_initializer='zeros')(z)
    z = activation_fn(z)
    z = Bidirectional(GRU(23, return_sequences=False,
                        kernel_regularizer=l1_l2(l1=l1_factor, l2=l2_factor),
                        kernel_initializer=initializer,
                        recurrent_initializer=initializer,
                        bias_initializer=initializer))(z)
    z = LayerNormalization(gamma_initializer=initializer, beta_initializer='zeros')(z)
    z = activation_fn(z)
    z = Dropout(dropout_rate)(z)
    lstm = Dense(32, kernel_regularizer=l1_l2(l1=l1_factor, l2=l2_factor),
               kernel_initializer=initializer,
               bias_initializer=initializer)(z)
    lstm = LayerNormalization(gamma_initializer=initializer, beta_initializer='zeros')(lstm)
    lstm = activation_fn(lstm)
    lstm = Flatten()(lstm)
    combined = Concatenate()([convlstm, conv, lstm])
    fusion = Dense(192, kernel_regularizer=l1_l2(l1=l1_factor, l2=l2_factor),
                 kernel_initializer=initializer,
                 bias_initializer=initializer)(combined)
    fusion = LayerNormalization(gamma_initializer=initializer, beta_initializer='zeros')(fusion)
    fusion = activation_fn(fusion)
    fusion = Dropout(dropout_rate)(fusion)
    output = Dense(1, activation='linear',
                 kernel_initializer=initializer,
                 bias_initializer=initializer)(fusion)
    model = Model(inputs=[convlstm_input, conv_input, lstm_input], outputs=output)
    optimizer = Adam(
        learning_rate=0.001,
        beta_1=0.9,
        beta_2=0.999,
        epsilon=1e-07,
        amsgrad=True
    )
    model.compile(
        optimizer=optimizer,
        loss=robust_asymmetric_huber_loss,
        metrics=['mae', 'mse', r2_metric]
    )
    model.summary()
    return model