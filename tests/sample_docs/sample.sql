-- utility package
CREATE OR REPLACE PACKAGE BODY xdmc_demo_pkg AS
  PROCEDURE log_msg(p_msg VARCHAR2) IS
  BEGIN
    dbms_output.put_line(p_msg);
  END;
END xdmc_demo_pkg;
/
CREATE OR REPLACE VIEW xdmc_open_orders_v AS
SELECT header_id, order_number FROM oe_order_headers_all WHERE open_flag = 'Y';
