
import sys
import json
import argparse
import traceback

import torch
import torch.nn as nn

from torchvision import transforms, models

from PIL import Image


def CNN():

    model = models.resnet18(
        weights=None
    )

    for param in model.parameters():
        param.requires_grad = False

    for param in model.layer4.parameters():
        param.requires_grad = True

    model.fc = nn.Sequential(
        nn.Linear(model.fc.in_features, 128),
        nn.ReLU(),
        nn.Dropout(0.4),
        nn.Linear(128, 10)
    )

    return model


def print_json(payload):
    print(json.dumps(payload, ensure_ascii=False), flush=True)


def load_model(model_path):

    device = "cuda" if torch.cuda.is_available() else "cpu"

    checkpoint = torch.load(
        model_path,
        map_location=device,
        weights_only=False
    )

    model = CNN().to(device)

    if (
        isinstance(checkpoint, dict)
        and "model_state_dict" in checkpoint
    ):

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        classes = checkpoint.get(
            "classes",
            []
        )

        config = checkpoint.get(
            "config",
            {}
        )

    else:

        model.load_state_dict(checkpoint)

        classes = []
        config = {}

    model.eval()

    transform = transforms.Compose([

        transforms.Resize((224, 224)),

        transforms.ToTensor(),

        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    return (
        model,
        classes,
        config,
        device,
        transform
    )


def predict_image(
    model,
    classes,
    device,
    transform,
    image_path
):

    image = Image.open(
        image_path
    ).convert("RGB")

    tensor = transform(
        image
    ).unsqueeze(0).to(device)

    with torch.no_grad():

        outputs = model(tensor)

        probabilities = torch.softmax(
            outputs,
            dim=1
        )[0]

        predicted_index = int(
            torch.argmax(probabilities).item()
        )

        confidence = float(
            probabilities[predicted_index].item()
        )

    if (
        classes
        and predicted_index < len(classes)
    ):

        predicted_class = classes[
            predicted_index
        ]

    else:

        predicted_class = (
            f"classe_indice_{predicted_index}"
        )

    top_k = min(
        3,
        probabilities.shape[0]
    )

    top_values, top_indices = torch.topk(
        probabilities,
        k=top_k
    )

    top_predictions = []

    for value, index in zip(
        top_values.tolist(),
        top_indices.tolist()
    ):

        index = int(index)

        if (
            classes
            and index < len(classes)
        ):

            class_name = classes[index]

        else:

            class_name = (
                f"classe_indice_{index}"
            )

        top_predictions.append({

            "class": class_name,

            "index": index,

            "confidence": float(value)
        })

    return {

        "predictedClass": predicted_class,

        "predictedIndex": predicted_index,

        "confidence": confidence,

        "topPredictions": top_predictions
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        required=True
    )

    args = parser.parse_args()

    try:

        (
            model,
            classes,
            config,
            device,
            transform
        ) = load_model(args.model)

        print_json({

            "status": "ready",

            "message":
                "Modelo carregado com sucesso.",

            "device": device,

            "classes": classes,

            "config": config
        })

    except Exception as e:

        print_json({

            "status": "startup_error",

            "message": str(e),

            "traceback":
                traceback.format_exc()
        })

        sys.exit(1)

    for line in sys.stdin:

        try:

            request = json.loads(line)

            request_id = request.get("id")

            image_path = request.get(
                "imagePath"
            )

            if not image_path:

                raise ValueError(
                    "Campo imagePath não foi informado."
                )

            result = predict_image(

                model=model,

                classes=classes,

                device=device,

                transform=transform,

                image_path=image_path
            )

            print_json({

                "id": request_id,

                "ok": True,

                "result": result
            })

        except Exception as e:

            print_json({

                "id":
                    request.get("id")
                    if "request" in locals()
                    else None,

                "ok": False,

                "error": str(e),

                "traceback":
                    traceback.format_exc()
            })


if __name__ == "__main__":
    main()
