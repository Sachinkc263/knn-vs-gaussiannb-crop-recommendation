def predict_crop(model, scaler, encoder, data):

    data_scaled = scaler.transform(data)

    prediction = model.predict(data_scaled)

    crop = encoder.inverse_transform(prediction)

    return crop[0]
