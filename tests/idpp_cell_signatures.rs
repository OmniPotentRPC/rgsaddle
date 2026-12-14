//! Restored `Cell` seeds match `ImageCell::Full` and free space.

use ndarray::{Array1, Array2, array};
use rgsaddle::mic::{self, Cell, ImageCell};
use rgsaddle::{
    IdppConfig, SidppAlternatingConfig, idpp_path_fixed, idpp_path_fixed_image, linear_path,
    linear_path_image, sidpp_alternating_inverse_distance_path,
    sidpp_alternating_inverse_distance_path_image, sidpp_alternating_path,
    sidpp_alternating_path_image,
};

fn bits(values: impl IntoIterator<Item = f64>) -> Vec<u64> {
    values.into_iter().map(f64::to_bits).collect()
}

fn assert_same(label: &str, left: &Array2<f64>, right: &Array2<f64>) {
    assert_eq!(
        bits(left.iter().copied()),
        bits(right.iter().copied()),
        "{label}"
    );
}

#[test]
fn restored_cell_signatures_match_the_image_functions() {
    let cell = Cell::ortho(10.0, 10.0, 10.0).unwrap();
    let image = ImageCell::Full(cell);
    let mut full = Array1::from(vec![15.0, -13.0, 4.0, 1.5]);
    let mut wrapped = full.clone();
    mic::wrap_difference(&cell, &mut full);
    mic::wrap_difference_image(&image, &mut wrapped);
    assert_eq!(
        bits(full.iter().copied()),
        bits(wrapped.iter().copied()),
        "wrap"
    );
    assert_eq!(full[3].to_bits(), 1.5f64.to_bits());

    let reactant = array![0.2, -0.4, 0.1, 1.5, 0.3, -0.2];
    let product = array![0.2, -0.4, 0.1, 8.7, -0.5, 0.6];
    let idpp = IdppConfig::default()
        .with_max_iterations(4)
        .with_grad_tol(1e-6)
        .with_max_move(0.1);
    let sidpp = SidppAlternatingConfig::default()
        .with_short_iterations(2)
        .with_final_iterations(2)
        .with_force_tol(1e-3)
        .with_max_move(0.1)
        .with_spring(5.0)
        .with_pull(IdppConfig::default().with_max_iterations(2));

    let compare = |cell_arg: Option<&Cell>, image_arg: Option<&ImageCell>, label: &str| {
        let line = linear_path(reactant.view(), product.view(), 4, cell_arg).unwrap();
        let line_image = linear_path_image(reactant.view(), product.view(), 4, image_arg).unwrap();
        assert_same(&format!("{label} linear"), &line, &line_image);

        for (mask_label, mask) in [("unmasked", &[][..]), ("masked", &[true, false][..])] {
            let fixed =
                idpp_path_fixed(reactant.view(), product.view(), 4, cell_arg, mask, &idpp).unwrap();
            let fixed_image =
                idpp_path_fixed_image(reactant.view(), product.view(), 4, image_arg, mask, &idpp)
                    .unwrap();
            assert_same(&format!("{label} {mask_label} idpp"), &fixed, &fixed_image);

            let sequential =
                sidpp_alternating_path(reactant.view(), product.view(), 4, cell_arg, mask, &sidpp)
                    .unwrap();
            let sequential_image = sidpp_alternating_path_image(
                reactant.view(),
                product.view(),
                4,
                image_arg,
                mask,
                &sidpp,
            )
            .unwrap();
            assert_same(
                &format!("{label} {mask_label} sequential"),
                &sequential,
                &sequential_image,
            );

            let inverse = sidpp_alternating_inverse_distance_path(
                reactant.view(),
                product.view(),
                4,
                cell_arg,
                mask,
                &sidpp,
            )
            .unwrap();
            let inverse_image = sidpp_alternating_inverse_distance_path_image(
                reactant.view(),
                product.view(),
                4,
                image_arg,
                mask,
                &sidpp,
            )
            .unwrap();
            assert_same(
                &format!("{label} {mask_label} inverse"),
                &inverse,
                &inverse_image,
            );
        }
    };

    compare(Some(&cell), Some(&image), "full");
    compare(None, None, "free");
}
